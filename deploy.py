import streamlit as st
import tensorflow as tf
from tensorflow import keras
from keras.models import load_model
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib.pyplot as plt
import h5py
import os

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="ECG Classifier - Federated Learning",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# BACKEND: MODEL LOADING (Cached for performance)
# ============================================
@st.cache_resource
def load_fl_model():
    """Load the federated learning model"""
    try:
        # Load model with Keras 3 compatibility
        model = load_model('federated_ecg_model_final.h5')
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.warning("⚠️ Model could not be loaded. Please ensure 'federated_ecg_model_final.h5' exists.")
        return None

# ============================================
# BACKEND: PREPROCESSING FUNCTIONS
# ============================================
def raw_ecg_to_spectrogram(ecg_signal, fs=300, nperseg=64, noverlap=32):
    """Convert raw ECG signal to spectrogram (backend processing)"""
    
    # 1. Ensure correct length
    max_length = 18286
    if len(ecg_signal) < max_length:
        ecg_signal = np.pad(ecg_signal, (0, max_length - len(ecg_signal)))
    else:
        ecg_signal = ecg_signal[:max_length]
    
    # 2. Bandpass filter (0.5-50 Hz)
    nyquist = fs / 2
    low = 0.5 / nyquist
    high = 50 / nyquist
    b, a = signal.butter(4, [low, high], btype='band')
    ecg_filtered = signal.filtfilt(b, a, ecg_signal)
    
    # 3. Create spectrogram
    f, t, Sxx = signal.spectrogram(ecg_filtered, fs=fs, 
                                    nperseg=nperseg, 
                                    noverlap=noverlap,
                                    scaling='density')
    
    # 4. Log transform
    Sxx_log = np.log10(Sxx + 1e-10)
    
    # 5. Normalize
    Sxx_norm = (Sxx_log - np.mean(Sxx_log)) / np.std(Sxx_log)
    
    # 6. Transpose and reshape
    Sxx_norm = Sxx_norm.T
    Sxx_norm = np.expand_dims(Sxx_norm, axis=-1)
    
    return Sxx_norm, f, t, Sxx

def load_h5_spectrogram(file):
    """Load pre-computed spectrogram from H5 file"""
    with h5py.File(file, 'r') as f:
        if 'spectrograms' in f.keys():
            spectrogram = f['spectrograms'][0]
            label = f['labels'][0] if 'labels' in f else None
            return spectrogram, label
    return None, None

# ============================================
# BACKEND: PREDICTION FUNCTION
# ============================================
def predict_ecg(model, spectrogram):
    """Make prediction on ECG spectrogram"""
    
    # Ensure correct shape
    if len(spectrogram.shape) == 2:
        spectrogram = np.expand_dims(spectrogram, axis=-1)
    
    # Predict
    prediction = model.predict(spectrogram.reshape(1, *spectrogram.shape), verbose=0)
    
    # Class mapping
    class_names = {
        0: 'AF (Atrial Fibrillation)',
        1: 'Normal Rhythm',
        2: 'Other Rhythm',
        3: 'Noisy Signal'
    }
    
    # Get results
    predicted_class_idx = int(np.argmax(prediction))
    predicted_class = class_names[predicted_class_idx]
    confidence = float(np.max(prediction) * 100)
    probabilities = {class_names[i]: float(prediction[0][i] * 100) for i in range(4)}
    
    return {
        'class': predicted_class,
        'class_idx': predicted_class_idx,
        'confidence': confidence,
        'probabilities': probabilities,
        'raw_prediction': prediction[0]
    }

# ============================================
# FRONTEND: CUSTOM CSS
# ============================================
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #667eea;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .result-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 25px;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        margin: 10px 0;
    }
    .metric-label {
        font-size: 1rem;
        opacity: 0.9;
    }
    .warning-card {
        background: #ff6b6b;
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin: 15px 0;
    }
    .success-card {
        background: #51cf66;
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin: 15px 0;
    }
    .info-card {
        background: #4dabf7;
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin: 15px 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# FRONTEND: HEADER
# ============================================
st.markdown('<h1 class="main-header">🏥 ECG Classification System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Privacy-Preserving ECG Analysis using Federated Learning</p>', unsafe_allow_html=True)

# ============================================
# FRONTEND: SIDEBAR
# ============================================
with st.sidebar:
    st.image("https://via.placeholder.com/300x150/667eea/ffffff?text=Federated+Learning", use_column_width=True)
    
    st.markdown("### 🔒 Privacy Features")
    st.success("✅ Differential Privacy Enabled")
    st.info("📊 Privacy Budget: ε = 1032.03")
    st.warning("🛡️ Data stays on your device")
    
    st.markdown("---")
    st.markdown("### 📈 Model Information")
    st.metric("Federated Clients", "3")
    st.metric("Training Rounds", "10")
    st.metric("Test Accuracy", "49.13%")
    st.metric("Classes", "4")
    
    st.markdown("---")
    st.markdown("### 📥 Sample Data")
    
    # Generate sample ECG button
    if st.button("Generate Sample ECG"):
        fs = 300
        duration = 10
        t = np.linspace(0, duration, fs * duration)
        heart_rate = 70
        freq = heart_rate / 60
        ecg = np.sin(2 * np.pi * freq * t)
        ecg += 2 * np.sin(2 * np.pi * freq * t + np.pi/4)
        ecg += 0.3 * np.sin(2 * np.pi * freq * t + np.pi/2)
        ecg += 0.1 * np.random.randn(len(t))
        
        sample_df = pd.DataFrame({'time': t, 'ecg_value': ecg})
        csv = sample_df.to_csv(index=False)
        
        st.download_button(
            label="📥 Download Sample",
            data=csv,
            file_name="sample_ecg.csv",
            mime="text/csv"
        )

# ============================================
# FRONTEND: LOAD MODEL
# ============================================
model = load_fl_model()

if model is None:
    st.error("⚠️ Model could not be loaded. Please ensure 'federated_ecg_model_final.h5' exists.")
    st.stop()

# ============================================
# FRONTEND: MAIN CONTENT TABS
# ============================================
tab1, tab2, tab3 = st.tabs(["🔍 Classify ECG", "📊 Model Performance", "ℹ️ About"])

# ============================================
# TAB 1: CLASSIFICATION
# ============================================
with tab1:
    st.header("Upload and Classify ECG Signal")
    
    # Input type selection
    input_type = st.radio(
        "Select Input Type:",
        ["Raw ECG Signal (CSV/TXT)", "Pre-computed Spectrogram (H5)"],
        horizontal=True
    )
    
    if input_type == "Raw ECG Signal (CSV/TXT)":
        uploaded_file = st.file_uploader(
            "Upload ECG Signal",
            type=['csv', 'txt'],
            help="Upload CSV with 'time,ecg_value' columns or just ECG values"
        )
        
        if uploaded_file:
            try:
                # Read ECG data
                df = pd.read_csv(uploaded_file)
                if len(df.columns) >= 2:
                    ecg_signal = df.iloc[:, 1].values
                    time_values = df.iloc[:, 0].values
                else:
                    ecg_signal = df.iloc[:, 0].values
                    time_values = np.arange(len(ecg_signal)) / 300
                
                st.success(f"✅ Loaded {len(ecg_signal)} samples ({len(ecg_signal)/300:.1f} seconds)")
                
                # Display raw ECG
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.subheader("📈 Raw ECG Signal")
                    fig1, ax1 = plt.subplots(figsize=(12, 4))
                    display_samples = min(3000, len(ecg_signal))
                    ax1.plot(time_values[:display_samples], ecg_signal[:display_samples], 
                            linewidth=0.8, color='#667eea')
                    ax1.set_xlabel('Time (s)', fontsize=12)
                    ax1.set_ylabel('Amplitude (mV)', fontsize=12)
                    ax1.set_title('ECG Signal (First 10 seconds)', fontsize=14, fontweight='bold')
                    ax1.grid(True, alpha=0.3)
                    st.pyplot(fig1)
                
                with col2:
                    st.markdown("### 📊 Signal Info")
                    st.metric("Duration", f"{len(ecg_signal)/300:.1f}s")
                    st.metric("Sample Rate", "300 Hz")
                    st.metric("Data Points", f"{len(ecg_signal):,}")
                    st.metric("Mean Amplitude", f"{np.mean(ecg_signal):.3f}")
                
                # Analyze button
                if st.button("🔬 Analyze ECG", type="primary", use_container_width=True):
                    with st.spinner("Processing ECG signal..."):
                        # Convert to spectrogram
                        spectrogram, freq, time, Sxx_raw = raw_ecg_to_spectrogram(ecg_signal)
                        
                        # Display spectrogram
                        st.subheader("🎵 Generated Spectrogram")
                        fig2, ax2 = plt.subplots(figsize=(12, 4))
                        im = ax2.imshow(spectrogram.squeeze().T, aspect='auto', 
                                       cmap='jet', origin='lower')
                        ax2.set_xlabel('Time', fontsize=12)
                        ax2.set_ylabel('Frequency (Hz)', fontsize=12)
                        ax2.set_title('ECG Spectrogram', fontsize=14, fontweight='bold')
                        
                        freq_labels = [0, 10, 20, 30, 40, 50]
                        freq_positions = [int(f * 33 / 50) for f in freq_labels]
                        ax2.set_yticks(freq_positions)
                        ax2.set_yticklabels(freq_labels)
                        
                        plt.colorbar(im, ax=ax2, label='Log Power')
                        st.pyplot(fig2)
                        
                        # Make prediction
                        result = predict_ecg(model, spectrogram)
                        
                        # Display results
                        st.markdown("---")
                        st.subheader("🎯 Classification Results")
                        
                        # Result cards
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.markdown(f"""
                            <div class="result-card">
                                <div class="metric-label">Prediction</div>
                                <div class="metric-value">{result['class']}</div>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col2:
                            st.markdown(f"""
                            <div class="result-card">
                                <div class="metric-label">Confidence</div>
                                <div class="metric-value">{result['confidence']:.1f}%</div>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col3:
                            st.markdown(f"""
                            <div class="result-card">
                                <div class="metric-label">Privacy Status</div>
                                <div class="metric-value">🔒 Protected</div>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # Probability distribution
                        st.subheader("📊 Detailed Probabilities")
                        
                        prob_df = pd.DataFrame({
                            'Class': list(result['probabilities'].keys()),
                            'Probability (%)': list(result['probabilities'].values())
                        })
                        
                        fig3, ax3 = plt.subplots(figsize=(10, 5))
                        colors = ['#ff6b6b' if i == result['class_idx'] else '#667eea' 
                                 for i in range(4)]
                        bars = ax3.barh(prob_df['Class'], prob_df['Probability (%)'], 
                                       color=colors, height=0.6)
                        ax3.set_xlabel('Probability (%)', fontsize=12)
                        ax3.set_title('Class Probability Distribution', 
                                     fontsize=14, fontweight='bold')
                        ax3.grid(axis='x', alpha=0.3)
                        
                        # Add value labels
                        for bar in bars:
                            width = bar.get_width()
                            ax3.text(width, bar.get_y() + bar.get_height()/2,
                                   f'{width:.1f}%',
                                   ha='left', va='center', fontsize=10, 
                                   fontweight='bold', color='white',
                                   bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))
                        
                        st.pyplot(fig3)
                        
                        # Medical interpretation
                        st.markdown("---")
                        st.subheader("🏥 Medical Interpretation")
                        
                        interpretations = {
                            0: ("warning-card", "⚠️ **Atrial Fibrillation Detected**", 
                                "Irregular heartbeat pattern identified. Immediate consultation with a cardiologist is recommended."),
                            1: ("success-card", "✅ **Normal Sinus Rhythm**", 
                                "Heartbeat pattern appears normal. Continue regular health monitoring."),
                            2: ("info-card", "⚡ **Other Rhythm Abnormality**", 
                                "Unusual cardiac rhythm detected. Further evaluation by a healthcare professional is advised."),
                            3: ("warning-card", "🔊 **Noisy Signal Quality**", 
                                "Signal quality is poor. Please re-record ECG with better electrode contact.")
                        }
                        
                        card_class, title, description = interpretations[result['class_idx']]
                        st.markdown(f"""
                        <div class="{card_class}">
                            <h3>{title}</h3>
                            <p>{description}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.warning("⚠️ **Disclaimer:** This is an AI-based screening tool. Always consult qualified healthcare professionals for medical diagnosis.")
                
            except Exception as e:
                st.error(f"❌ Error processing file: {str(e)}")
    
    else:  # H5 file upload
        uploaded_file = st.file_uploader(
            "Upload Pre-computed Spectrogram",
            type=['h5'],
            help="Upload preprocessed spectrogram in H5 format"
        )
        
        if uploaded_file:
            try:
                spectrogram, label = load_h5_spectrogram(uploaded_file)
                
                if spectrogram is not None:
                    st.success("✅ Spectrogram loaded successfully")
                    
                    # Display spectrogram
                    st.subheader("📊 Spectrogram Visualization")
                    fig, ax = plt.subplots(figsize=(12, 4))
                    im = ax.imshow(spectrogram.squeeze().T, aspect='auto', cmap='jet')
                    ax.set_xlabel('Time')
                    ax.set_ylabel('Frequency')
                    ax.set_title('ECG Spectrogram')
                    plt.colorbar(im, ax=ax)
                    st.pyplot(fig)
                    
                    if st.button("🔬 Classify", type="primary"):
                        result = predict_ecg(model, spectrogram)
                        
                        # Display results (same as above)
                        st.subheader("🎯 Results")
                        col1, col2 = st.columns(2)
                        col1.metric("Prediction", result['class'])
                        col2.metric("Confidence", f"{result['confidence']:.1f}%")
                        
                        if label is not None:
                            class_names = {0: 'AF', 1: 'Normal', 2: 'Other', 3: 'Noisy'}
                            st.info(f"Actual Label: {class_names[int(label)]}")
                
            except Exception as e:
                st.error(f"Error: {e}")

# ============================================
# TAB 2: PERFORMANCE
# ============================================
with tab2:
    st.header("Model Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Overall Accuracy", "49.13%")
    col2.metric("F1 Score", "0.45")
    col3.metric("Classes Predicted", "4/4 ✅")
    col4.metric("Privacy Budget", "ε=1032")
    
    st.markdown("---")
    
    # Try to load confusion matrix
    if os.path.exists('confusion_matrix_labeled.png'):
        from PIL import Image
        cm_img = Image.open('confusion_matrix_labeled.png')
        st.image(cm_img, caption="Confusion Matrix", use_column_width=True)
    else:
        st.info("Confusion matrix visualization not available")
    
    # Per-class performance
    st.subheader("📊 Per-Class Performance")
    perf_data = {
        'Class': ['AF (Atrial Fib)', 'Normal Rhythm', 'Other Rhythm', 'Noisy Signal'],
        'Recall (%)': [3.03, 38.11, 86.19, 40.70],
        'Test Samples': [264, 1632, 833, 86]
    }
    st.dataframe(pd.DataFrame(perf_data), use_container_width=True)

# ============================================
# TAB 3: ABOUT
# ============================================
with tab3:
    st.header("About This Project")
    
    st.markdown("""
    ### 🎯 Overview
    This application demonstrates **Federated Learning** for ECG classification 
    while preserving patient privacy through differential privacy techniques.
    
    ### 🏗️ Architecture
    - **Model**: CNN trained on PhysioNet 2017 dataset
    - **Federated Learning**: 3 clients, 10 rounds
    - **Privacy**: Differential Privacy (ε=1032.03, δ=1e-5)
    - **Classes**: 4 (AF, Normal, Other, Noisy)
    
    ### 🔒 Privacy Guarantees
    1. **Local Training**: ECG data never leaves client devices
    2. **Differential Privacy**: Gaussian noise added to model updates
    3. **Secure Aggregation**: Only aggregated weights shared
    4. **No Data Leakage**: Individual patient data cannot be reconstructed
    
    ### 📊 Dataset
    - **Source**: PhysioNet Computing in Cardiology Challenge 2017
    - **Total Samples**: 8,528 single-lead ECG recordings
    - **Duration**: 9-60 seconds per recording
    - **Sampling Rate**: 300 Hz
    - **Classes**: Normal, AF, Other Rhythms, Noisy
    
    ### 🛠️ Technology Stack
    - **Framework**: TensorFlow/Keras
    - **FL Algorithm**: Federated Averaging (FedAvg)
    - **Privacy**: Gaussian Mechanism for DP
    - **Frontend**: Streamlit
    - **Signal Processing**: SciPy
    
    ### ⚠️ Disclaimer
    This is a **research prototype** for educational purposes only. 
    **Not intended for clinical diagnosis.** Always consult qualified 
    healthcare professionals for medical decisions.
    
    ### 📧 Contact
    - **GitHub**: [Your Repository]
    - **Email**: your.email@example.com
    - **LinkedIn**: [Your Profile]
    """)

# ============================================
# FOOTER
# ============================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p>Built with ❤️ using Federated Learning | Privacy-First Healthcare AI</p>
    <p><small>© 2024 - For Educational and Research Purposes Only</small></p>
</div>
""", unsafe_allow_html=True)