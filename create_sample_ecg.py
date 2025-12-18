"""
Create sample ECG files from the dataset for testing the web app
"""
import h5py
import numpy as np
import pandas as pd
from scipy import signal

# Load the preprocessed data
print("Loading dataset...")
with h5py.File('preprocessed_spectrograms.h5', 'r') as f:
    spectrograms = f['spectrograms'][:]
    labels = f['labels'][:]
    val_indices = f['val_indices'][:]

# Get one sample from each class from validation set
class_samples = {}
class_names = {0: 'AF', 1: 'Normal', 2: 'Other', 3: 'Noisy'}

print("\nSearching for samples from each class...")
for cls in range(4):
    # Find first occurrence of this class in validation set
    for idx in val_indices:
        if labels[idx] == cls:
            class_samples[cls] = {
                'spectrogram': spectrograms[idx],
                'label': labels[idx],
                'index': idx
            }
            print(f"Found {class_names[cls]} sample at index {idx}")
            break

# Now we need to reconstruct raw ECG from spectrogram (inverse process)
# Since we don't have original raw ECG, we'll create synthetic ECG signals
# that when processed will give similar spectrograms

def create_synthetic_ecg(class_type, duration=10, fs=300):
    """
    Create synthetic ECG signal based on class type
    
    Args:
        class_type: 0=AF, 1=Normal, 2=Other, 3=Noisy
        duration: Duration in seconds
        fs: Sampling frequency
    
    Returns:
        time, ecg_signal
    """
    t = np.linspace(0, duration, fs * duration)
    
    if class_type == 1:  # Normal
        # Regular sinus rhythm at 70 bpm
        heart_rate = 70
        freq = heart_rate / 60
        
        # P wave
        p_wave = 0.15 * np.sin(2 * np.pi * freq * t)
        
        # QRS complex (sharp peak)
        qrs_wave = 0.8 * np.sin(2 * np.pi * freq * t + np.pi/6)
        qrs_wave += 0.5 * np.sin(4 * np.pi * freq * t + np.pi/6)
        
        # T wave
        t_wave = 0.2 * np.sin(2 * np.pi * freq * t + np.pi/2)
        
        ecg = p_wave + qrs_wave + t_wave
        ecg += 0.05 * np.random.randn(len(t))  # Small noise
        
    elif class_type == 0:  # AF (Atrial Fibrillation)
        # Irregular rhythm, no clear P waves
        heart_rate = 110  # Faster, irregular
        
        ecg = np.zeros_like(t)
        for i in range(0, len(t), np.random.randint(int(0.4*fs), int(0.7*fs))):
            if i < len(t):
                # Irregular QRS complexes
                width = np.random.randint(10, 30)
                ecg[i:min(i+width, len(t))] += np.random.uniform(0.5, 1.0)
        
        # Add irregular baseline (fibrillation)
        ecg += 0.3 * np.sin(2 * np.pi * 5 * t)  # Higher frequency
        ecg += 0.2 * np.random.randn(len(t))  # More noise
        
    elif class_type == 2:  # Other rhythm
        # Bradycardia or other abnormal rhythm
        heart_rate = 50  # Slower than normal
        freq = heart_rate / 60
        
        # Abnormal pattern
        ecg = 0.6 * np.sin(2 * np.pi * freq * t)
        ecg += 0.3 * np.sin(2 * np.pi * freq * 1.5 * t + np.pi/4)
        ecg += 0.4 * np.sin(2 * np.pi * freq * 0.5 * t)
        ecg += 0.08 * np.random.randn(len(t))
        
    else:  # Noisy
        # Very noisy signal
        heart_rate = 75
        freq = heart_rate / 60
        
        # Weak signal
        ecg = 0.3 * np.sin(2 * np.pi * freq * t)
        ecg += 0.2 * np.sin(2 * np.pi * freq * t + np.pi/4)
        
        # Strong noise
        ecg += 0.5 * np.random.randn(len(t))
        
        # Add powerline interference
        ecg += 0.3 * np.sin(2 * np.pi * 50 * t)  # 50 Hz
    
    # Normalize
    ecg = (ecg - np.mean(ecg)) / np.std(ecg)
    ecg = ecg * 0.5  # Scale to realistic mV range
    
    return t, ecg

# Create sample files for each class
print("\n" + "="*60)
print("CREATING SAMPLE ECG FILES")
print("="*60)

for cls, name in class_names.items():
    print(f"\nCreating {name} ECG sample...")
    
    # Generate synthetic ECG
    time, ecg_signal = create_synthetic_ecg(cls, duration=10, fs=300)
    
    # Create DataFrame
    df = pd.DataFrame({
        'time': time,
        'ecg_value': ecg_signal
    })
    
    # Save to CSV
    filename = f'sample_{name.lower()}_ecg.csv'
    df.to_csv(filename, index=False)
    
    print(f"✅ Saved: {filename}")
    print(f"   Expected Label: {name}")
    print(f"   Duration: 10 seconds")
    print(f"   Samples: {len(ecg_signal)}")
    print(f"   Mean: {np.mean(ecg_signal):.4f}")
    print(f"   Std: {np.std(ecg_signal):.4f}")

print("\n" + "="*60)
print("SAMPLE FILES CREATED SUCCESSFULLY")
print("="*60)
print("\nYou can now use these files to test your Streamlit app:")
print("  1. sample_normal_ecg.csv  → Should predict: Normal Rhythm")
print("  2. sample_af_ecg.csv      → Should predict: AF (Atrial Fibrillation)")
print("  3. sample_other_ecg.csv   → Should predict: Other Rhythm")
print("  4. sample_noisy_ecg.csv   → Should predict: Noisy Signal")
print("\n💡 Upload any of these CSV files in your web app to test!")
print("="*60)
