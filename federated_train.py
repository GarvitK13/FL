# Federated Learning with Privacy Metrics and Visualization
import numpy as np
import h5py
import tensorflow as tf
from tensorflow.keras import optimizers
from tensorflow.keras.models import clone_model, load_model
from tqdm import tqdm
import time

# Set matplotlib backend 
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report, f1_score
import json

# Configuration 
NUM_CLIENTS = 5
ROUNDS = 10 
LOCAL_EPOCHS = 2  
BATCH_SIZE = 128  
LEARNING_RATE = 0.0005  
DP_NOISE_MULTIPLIER = 0.01
PRIVACY_BUDGET_EPSILON = 1.0  

tf.keras.mixed_precision.set_global_policy('mixed_float16')

# Load preprocessed data
DATA_FILE = 'preprocessed_spectrograms.h5'
with h5py.File(DATA_FILE, 'r') as f:
    X_all = f['spectrograms'][:]
    y_all = f['labels'][:]
    train_indices = f['train_indices'][:]
    val_indices = f['val_indices'][:]

X_train = X_all[train_indices]
y_train = y_all[train_indices]
X_test = X_all[val_indices]
y_test = y_all[val_indices]

print(f"Data loaded: X_train={X_train.shape}, y_train={y_train.shape}")
print(f"             X_test={X_test.shape}, y_test={y_test.shape}")

# Load base model
MODEL_FILE = 'ecg_classification_model.h5'
base_model = load_model(MODEL_FILE)
print(f"Base model loaded from {MODEL_FILE}")

# Compile
base_model.compile(
    optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Distribute data to clients
client_size = len(X_train) // NUM_CLIENTS
client_datasets = []
for i in range(NUM_CLIENTS):
    start_idx = i * client_size
    end_idx = start_idx + client_size if i < NUM_CLIENTS - 1 else len(X_train)
    client_datasets.append((X_train[start_idx:end_idx], y_train[start_idx:end_idx]))

print(f"Data distributed to {NUM_CLIENTS} clients")

# Show client data distribution
for i, (X_c, y_c) in enumerate(client_datasets):
    unique, counts = np.unique(y_c, return_counts=True)
    print(f"  Client {i}: {len(y_c)} samples, classes: {dict(zip(unique, counts))}")

# Compute class weights for imbalance
unique_classes, counts = np.unique(y_train, return_counts=True)
total_samples = len(y_train)
global_class_weights = {cls: total_samples / (len(unique_classes) * count) for cls, count in zip(unique_classes, counts)}
print(f"\nClass weights: {global_class_weights}")
print(f"Class mapping: 0=AF, 1=Normal, 2=Other, 3=Noisy")

# Privacy tracking
privacy_metrics = {
    'noise_added_per_round': [],
    'weight_changes': [],
    'epsilon_spent': [],
    'delta': 1e-5
}

# Performance tracking
performance_metrics = {
    'round': [],
    'train_accuracy': [],
    'train_loss': [],
    'test_accuracy': [],
    'test_loss': [],
    'f1_score': [],
    'round_time': [],
    'client_variance': []
}

def train_client(client_id, model, X_train, y_train, epochs, batch_size, class_weights, noise_multiplier):
    """Train client model locally with progress tracking"""
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        verbose=0  
    )
    
    weights = model.get_weights()
    
    # Calculate noise statistics
    noise_stats = []
    
    # Apply Differential Privacy
    noisy_weights = []
    for w in weights:
        noise = np.random.normal(0, noise_multiplier * np.std(w), w.shape)
        noise_stats.append({
            'mean': np.mean(np.abs(noise)),
            'std': np.std(noise),
            'snr': np.std(w) / np.std(noise) if np.std(noise) > 0 else float('inf')
        })
        noisy_weights.append(w + noise)
        
    return noisy_weights, history.history['accuracy'][-1], history.history['loss'][-1], noise_stats

def aggregate_weights(weights_list):
    """FedAvg Aggregation"""
    new_weights = []
    for weights in zip(*weights_list):
        new_weights.append(np.mean(weights, axis=0))
    return new_weights

def compute_weight_difference(old_weights, new_weights):
    """Compute L2 norm of weight changes"""
    diff = 0
    for old, new in zip(old_weights, new_weights):
        diff += np.sum((old - new) ** 2)
    return np.sqrt(diff)

def estimate_epsilon(noise_multiplier, num_rounds, num_clients, delta=1e-5):
    """Simple epsilon estimation for DP"""
    # Simplified calculation
    sensitivity = 1.0
    epsilon_per_round = (sensitivity * num_clients) / (noise_multiplier * np.sqrt(2 * np.log(1.25 / delta)))
    return epsilon_per_round * num_rounds

# Federated Learning Loop
global_weights = base_model.get_weights()
global_accuracies = []

print("\n" + "="*60)
print("FEDERATED LEARNING STARTING")
print("="*60)
print(f"  Configuration:")
print(f"  Clients: {NUM_CLIENTS}")
print(f"  Rounds: {ROUNDS}")
print(f"  Local Epochs: {LOCAL_EPOCHS}")
print(f"  Batch Size: {BATCH_SIZE}")
print(f"  Learning Rate: {LEARNING_RATE}")
print(f"  Privacy Noise Multiplier: {DP_NOISE_MULTIPLIER}")
print(f"  Mixed Precision: Enabled (faster training)")
print(f"  Estimated time: ~{ROUNDS * 1.5:.0f} minutes (approx 1.5min/round)")
print(f"  Privacy Budget: ε ≈ {estimate_epsilon(DP_NOISE_MULTIPLIER, ROUNDS, NUM_CLIENTS):.2f}, δ = {privacy_metrics['delta']}")
print("="*60 + "\n")

try:
    for round_num in tqdm(range(ROUNDS), desc="🌐 Federated Rounds", unit="round", position=0):
        round_start = time.time()
        
        old_global_weights = [w.copy() for w in global_weights]
        local_weights_list = []
        local_accuracies = []
        local_losses = []
        all_noise_stats = []
        
        
        client_pbar = tqdm(range(NUM_CLIENTS), 
                          desc=f"  ├─ Round {round_num+1}/{ROUNDS} Clients", 
                          leave=False, 
                          unit="client",
                          position=1)
        
        for client_id in client_pbar:
            X_c, y_c = client_datasets[client_id]
            
            
            client_pbar.set_postfix({'samples': len(X_c), 'status': 'training'})
            
            
            client_model = clone_model(base_model)
            client_model.set_weights(global_weights)
            client_model.compile(
                optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            
            w, acc, loss, noise_stats = train_client(
                client_id, client_model, X_c, y_c, 
                LOCAL_EPOCHS, BATCH_SIZE, global_class_weights, DP_NOISE_MULTIPLIER
            )
            
            client_pbar.set_postfix({'samples': len(X_c), 'acc': f'{acc:.3f}'})
            
            local_weights_list.append(w)
            local_accuracies.append(acc)
            local_losses.append(loss)
            all_noise_stats.extend(noise_stats)
        
        client_pbar.close()
        
        
        global_weights = aggregate_weights(local_weights_list)
        
        
        weight_diff = compute_weight_difference(old_global_weights, global_weights)
        privacy_metrics['weight_changes'].append(weight_diff)
        
        avg_noise = np.mean([stat['mean'] for stat in all_noise_stats])
        privacy_metrics['noise_added_per_round'].append(avg_noise)
        
        epsilon_so_far = estimate_epsilon(DP_NOISE_MULTIPLIER, round_num + 1, NUM_CLIENTS)
        privacy_metrics['epsilon_spent'].append(epsilon_so_far)
        
        # Compute round statistics
        avg_acc = np.mean(local_accuracies)
        avg_loss = np.mean(local_losses)
        acc_variance = np.var(local_accuracies)
        global_accuracies.append(avg_acc)
        
        # Evaluate on test set
        base_model.set_weights(global_weights)
        test_loss, test_acc = base_model.evaluate(X_test, y_test, verbose=0)
        y_pred_probs = base_model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # Track performance
        round_time = time.time() - round_start
        performance_metrics['round'].append(round_num + 1)
        performance_metrics['train_accuracy'].append(avg_acc)
        performance_metrics['train_loss'].append(avg_loss)
        performance_metrics['test_accuracy'].append(test_acc)
        performance_metrics['test_loss'].append(test_loss)
        performance_metrics['f1_score'].append(f1)
        performance_metrics['round_time'].append(round_time)
        performance_metrics['client_variance'].append(acc_variance)
        
        # Detailed progress output
        tqdm.write(f"  └─ Round {round_num + 1}/{ROUNDS} Complete:")
        tqdm.write(f"     Train: Acc={avg_acc:.4f}±{np.sqrt(acc_variance):.4f}, Loss={avg_loss:.4f}")
        tqdm.write(f"     Test:  Acc={test_acc:.4f}, Loss={test_loss:.4f}, F1={f1:.4f}")
        tqdm.write(f"     Privacy: ε={epsilon_so_far:.2f}, Δw={weight_diff:.6f}")
        tqdm.write(f"     Time: {round_time:.1f}s\n")

except KeyboardInterrupt:
    print("\n" + "="*60)
    print("  TRAINING INTERRUPTED BY USER")
    print("="*60)
    print("Saving current progress...")

finally:
    print("\n" + "="*60)
    print("FEDERATED LEARNING COMPLETE")
    print("="*60)
    
    # Update base model with final global weights
    base_model.set_weights(global_weights)
    base_model.save('federated_ecg_model.h5')
    print("✅ Final federated model saved as 'federated_ecg_model.h5'")
    
    if global_accuracies:
        print(f" Final Train Accuracy: {performance_metrics['train_accuracy'][-1]:.4f}")
        print(f" Final Test Accuracy: {performance_metrics['test_accuracy'][-1]:.4f}")
        print(f" Final F1 Score: {performance_metrics['f1_score'][-1]:.4f}")
        print(f" Total Privacy Budget Spent: ε = {privacy_metrics['epsilon_spent'][-1]:.2f}")
        print(f" Total Training Time: {sum(performance_metrics['round_time']):.1f}s ({sum(performance_metrics['round_time'])/60:.1f} min)")
    
    # Save metrics to JSON
    metrics_to_save = {
        'performance': performance_metrics,
        'privacy': {k: [float(v) if isinstance(v, (np.floating, float)) else v for v in val] if isinstance(val, list) else val 
                   for k, val in privacy_metrics.items()},
        'config': {
            'num_clients': NUM_CLIENTS,
            'rounds': ROUNDS,
            'local_epochs': LOCAL_EPOCHS,
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'dp_noise': DP_NOISE_MULTIPLIER
        }
    }
    with open('federated_metrics.json', 'w') as f:
        json.dump(metrics_to_save, f, indent=2)
    print(" Metrics saved to 'federated_metrics.json'")
    
    print("="*60)


print("\n" + "="*60)
print("EVALUATING FEDERATED MODEL")
print("="*60)
test_loss, test_acc = base_model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# Check predictions distribution
y_pred = base_model.predict(X_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)
unique_pred, pred_counts = np.unique(y_pred_classes, return_counts=True)
print(f"\nPredictions distribution:")
for cls, count in zip(unique_pred, pred_counts):
    print(f"   Class {cls}: {count} ({count/len(y_pred_classes)*100:.1f}%)")
print("="*60)


# VISUALIZATION: Privacy and Performance Metrics
print("\n" + "="*60)
print("GENERATING VISUALIZATIONS")
print("="*60)

fig, axes = plt.subplots(3, 2, figsize=(15, 12))
fig.suptitle('Federated Learning: Performance & Privacy Metrics', fontsize=16, fontweight='bold')

# Training and Test Accuracy
ax = axes[0, 0]
ax.plot(performance_metrics['round'], performance_metrics['train_accuracy'], 'b-o', label='Train Accuracy', linewidth=2)
ax.plot(performance_metrics['round'], performance_metrics['test_accuracy'], 'r-s', label='Test Accuracy', linewidth=2)
ax.set_xlabel('Round', fontweight='bold')
ax.set_ylabel('Accuracy', fontweight='bold')
ax.set_title('Accuracy Over Rounds')
ax.legend()
ax.grid(True, alpha=0.3)

# Loss Over Rounds
ax = axes[0, 1]
ax.plot(performance_metrics['round'], performance_metrics['train_loss'], 'b-o', label='Train Loss', linewidth=2)
ax.plot(performance_metrics['round'], performance_metrics['test_loss'], 'r-s', label='Test Loss', linewidth=2)
ax.set_xlabel('Round', fontweight='bold')
ax.set_ylabel('Loss', fontweight='bold')
ax.set_title('Loss Over Rounds')
ax.legend()
ax.grid(True, alpha=0.3)

# 3. F1 Score
ax = axes[1, 0]
ax.plot(performance_metrics['round'], performance_metrics['f1_score'], 'g-D', linewidth=2)
ax.set_xlabel('Round', fontweight='bold')
ax.set_ylabel('F1 Score (Weighted)', fontweight='bold')
ax.set_title('F1 Score Over Rounds')
ax.grid(True, alpha=0.3)

# Privacy Budget (Epsilon) Spent
ax = axes[1, 1]
ax.plot(performance_metrics['round'], privacy_metrics['epsilon_spent'], 'purple', marker='o', linewidth=2)
ax.axhline(y=PRIVACY_BUDGET_EPSILON, color='r', linestyle='--', label=f'Target ε={PRIVACY_BUDGET_EPSILON}')
ax.set_xlabel('Round', fontweight='bold')
ax.set_ylabel('Privacy Budget (ε)', fontweight='bold')
ax.set_title('Privacy Budget Consumption')
ax.legend()
ax.grid(True, alpha=0.3)

# Weight Changes Per Round
ax = axes[2, 0]
ax.plot(performance_metrics['round'], privacy_metrics['weight_changes'], 'orange', marker='s', linewidth=2)
ax.set_xlabel('Round', fontweight='bold')
ax.set_ylabel('L2 Norm of Weight Changes', fontweight='bold')
ax.set_title('Model Weight Changes Per Round')
ax.grid(True, alpha=0.3)

# Client Variance
ax = axes[2, 1]
ax.plot(performance_metrics['round'], performance_metrics['client_variance'], 'brown', marker='^', linewidth=2)
ax.set_xlabel('Round', fontweight='bold')
ax.set_ylabel('Accuracy Variance', fontweight='bold')
ax.set_title('Client Accuracy Variance')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('federated_metrics_visualization.png', dpi=300, bbox_inches='tight')
print(" Metrics visualization saved as 'federated_metrics_visualization.png'")

# Confusion Matrix
print("\nGenerating confusion matrix...")
cm = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['AF (A)', 'Normal (N)', 'Other (O)', 'Noisy (~)'],
            yticklabels=['AF (A)', 'Normal (N)', 'Other (O)', 'Noisy (~)'],
            cbar_kws={'label': 'Count'})
plt.title('Federated Learning - Confusion Matrix', fontsize=16, pad=20, fontweight='bold')
plt.ylabel('True Label', fontsize=13, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=13, fontweight='bold')

# Add accuracy per class as text
for i in range(len(cm)):
    class_total = np.sum(cm[i, :])
    class_correct = cm[i, i]
    class_acc = class_correct / class_total if class_total > 0 else 0
    plt.text(len(cm) + 0.5, i + 0.5, f'{class_acc:.2%}', 
             ha='center', va='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('confusion_matrix_final.png', dpi=300, bbox_inches='tight')
print(" Confusion matrix saved as 'confusion_matrix_final.png'")

# Classification Report
print("\n" + "="*60)
print("CLASSIFICATION REPORT")
print("="*60)
class_names = ['AF/A (0)', 'Normal/N (1)', 'Other/O (2)', 'Noisy/~ (3)']
print(classification_report(y_test, y_pred_classes, target_names=class_names, digits=4))

# Privacy-Utility Tradeoff
print("\n" + "="*60)
print("PRIVACY-UTILITY TRADEOFF ANALYSIS")
print("="*60)
print(f"Final Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"Privacy Cost: ε = {privacy_metrics['epsilon_spent'][-1]:.2f} (δ = {privacy_metrics['delta']})")
print(f"Utility/Privacy Ratio: {test_acc / privacy_metrics['epsilon_spent'][-1]:.4f}")
print(f"Average Noise per Round: {np.mean(privacy_metrics['noise_added_per_round']):.6f}")
print(f"Total Weight Change: {sum(privacy_metrics['weight_changes']):.6f}")
print("="*60)

print("\n All visualizations and metrics generated successfully!")
