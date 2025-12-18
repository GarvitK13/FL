import numpy as np
import h5py
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

print("Loading test data...")
with h5py.File('preprocessed_spectrograms.h5', 'r') as f:
    X_all = f['spectrograms'][:]
    y_all = f['labels'][:]
    val_indices = f['val_indices'][:]

X_test = X_all[val_indices]
y_test = y_all[val_indices]
print(f"Test data: {X_test.shape}")

print("\nLoading trained federated model...")
model = tf.keras.models.load_model('federated_ecg_model.h5')

print("\nMaking predictions...")
y_pred = model.predict(X_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)

print("\n" + "="*60)
print("CONFUSION MATRIX")
print("="*60)

cm = confusion_matrix(y_test, y_pred_classes)
print("\nConfusion Matrix (rows=true, cols=predicted):")
print(cm)


plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['AF (A)', 'Normal (N)', 'Other (O)', 'Noisy (~)'],
            yticklabels=['AF (A)', 'Normal (N)', 'Other (O)', 'Noisy (~)'],
            cbar_kws={'label': 'Count'})
plt.title('Federated Learning - Confusion Matrix', fontsize=16, pad=20, fontweight='bold')
plt.ylabel('True Label', fontsize=13, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n✅ Confusion matrix saved as 'confusion_matrix.png'")


print("\n" + "="*60)
print("CLASSIFICATION REPORT")
print("="*60)
class_names = ['AF/A (0)', 'Normal/N (1)', 'Other/O (2)', 'Noisy/~ (3)']
print(classification_report(y_test, y_pred_classes, target_names=class_names, digits=4))

print("\n" + "="*60)
print("PER-CLASS METRICS")
print("="*60)
for i in range(len(class_names)):
    class_total = np.sum(y_test == i)
    class_correct = np.sum((y_test == i) & (y_pred_classes == i))
    class_acc = class_correct / class_total if class_total > 0 else 0
    print(f"{class_names[i]:15} - Total: {class_total:4}, Correct: {class_correct:4}, Accuracy: {class_acc:.4f}")

print("="*60)
