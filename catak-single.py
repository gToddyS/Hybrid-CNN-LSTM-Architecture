import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ================= EXPERIMENT CONFIGURATION (CATAK OVR REPLICATION) =================
DATA_FILE = 'all_analysis_data.txt'
LABELS_FILE = 'labels.csv'

# EXACT Hyperparameters from the Paper:
MAX_NB_WORDS = 5000       
MAX_SEQUENCE_LENGTH = 342 # Input (None, 342)
EMBEDDING_DIM = 32        # Output (None, 342, 32)
LSTM_UNITS = 200          # Output (None, 200)
DROPOUT_RATE = 0.2        
INITIALIZER = 'glorot_uniform' 
EPOCHS = 500              # FIXED: Will run exactly 500 epochs without early stopping
BATCH_SIZE = 32
# ====================================================================================

# 1. GPU SETUP
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

def clean_repetitions(line):
    words = line.strip().split()
    if not words: return ""
    cleaned = [words[0]]
    for word in words[1:]:
        if word != cleaned[-1]:
            cleaned.append(word)
    return " ".join(cleaned)

# 2. DATA LOADING
print(f"\n📥 Reading files...")
try:
    with open(DATA_FILE, 'r') as f:
        sequences = [clean_repetitions(line) for line in f.readlines()]
    with open(LABELS_FILE, 'r') as f:
        labels_text = [line.strip() for line in f.readlines()]
except FileNotFoundError:
    print("❌ File not found. Please check 'all_analysis_data.txt' and 'labels.csv'.")
    exit()

# 3. GLOBAL PRE-PROCESSING
print("\n⚙️ Tokenizing and preparing data...")
label_encoder = LabelEncoder()
Y_encoded_total = label_encoder.fit_transform(labels_text)
unique_classes = label_encoder.classes_
NUM_CLASSES = len(unique_classes)
print(f"Classes ({NUM_CLASSES}): {unique_classes}")

tokenizer = Tokenizer(num_words=MAX_NB_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(sequences)
X_seq = tokenizer.texts_to_sequences(sequences)
X_processed = pad_sequences(X_seq, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')

# 80/20 Train-Test Split
X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
    X_processed, Y_encoded_total, test_size=0.2, random_state=42
)

# Matrix to store the probabilities of each model (Size: Test Samples x 8 Classes)
probability_matrix = np.zeros((len(y_test_full), NUM_CLASSES))

# Dictionary to store training history for ALL 8 models to plot later
all_histories = {}

# ================= TRAINING LOOP (ONE-VS-REST WITHOUT UNDERSAMPLING) =================
print(f"\n🔥 STARTING ONE-VS-REST TRAINING ({EPOCHS} EPOCHS MAX)...")
total_start = time.time()

for i, target_class in enumerate(unique_classes):
    print(f"\n" + "-"*70)
    print(f"🚀 [MODEL {i+1}/{NUM_CLASSES}] Expert on: {target_class.upper()}")
    
    tf.keras.backend.clear_session() # Clear GPU memory to avoid overflow

    # Create binary labels: 1 if it is the target class, 0 if it is not
    y_train_binary = (y_train_full == i).astype(int)
    y_test_binary = (y_test_full == i).astype(int)

    print(f"⚖️ Dataset Distribution for this model:")
    print(f"   - Positives ({target_class}): {np.sum(y_train_binary == 1)}")
    print(f"   - Negatives (Others):    {np.sum(y_train_binary == 0)}")

    # --- MODEL (EXACT PAPER PARAMETERS) ---
    model = models.Sequential()
    model.add(layers.Embedding(input_dim=MAX_NB_WORDS, 
                               output_dim=EMBEDDING_DIM, 
                               input_length=MAX_SEQUENCE_LENGTH, 
                               embeddings_initializer=INITIALIZER))
    
    model.add(layers.LSTM(units=LSTM_UNITS, 
                          dropout=DROPOUT_RATE, 
                          kernel_initializer=INITIALIZER))
    
    # Single neuron with sigmoid for binary classification (Target vs Rest)
    model.add(layers.Dense(1, 
                           activation='sigmoid', 
                           kernel_initializer=INITIALIZER))
    
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

    # --- TRAINING (NO EARLY STOPPING) ---
    # The model will run for exactly 500 epochs to observe the full loss curve
    history = model.fit(X_train_full, y_train_binary, 
                        epochs=EPOCHS, 
                        batch_size=BATCH_SIZE, 
                        validation_data=(X_test_full, y_test_binary),
                        verbose=1)

    # Save the history of this specific class for plotting
    all_histories[target_class] = history.history

    # --- PREDICTION ---
    # Save the "certainty" of this specific binary model over the entire test set
    probs = model.predict(X_test_full)
    probability_matrix[:, i] = probs.flatten()
    print(f"✅ Probabilities for {target_class} collected.")

print("\n" + "="*60)
print("🏁 CONSOLIDATING RESULTS (ARGMAX)...")

# ================= CONSOLIDATION =================
y_pred_final = np.argmax(probability_matrix, axis=1)

print("\n--- FINAL CLASSIFICATION REPORT (CATAK OVR METHODOLOGY - 500 EPOCHS) ---")
print(classification_report(y_test_full, y_pred_final, target_names=unique_classes))

# ================= 1. CONFUSION MATRIX PLOT =================
cm = confusion_matrix(y_test_full, y_pred_final)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=unique_classes, yticklabels=unique_classes)
plt.title(f'Confusion Matrix: One-vs-Rest Single-Layer LSTM ({EPOCHS} Epochs)')
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.tight_layout()
plt.savefig('catak_ovr_replication_matrix_500epochs.png', dpi=300)
print("🖼️ Final Matrix saved to 'catak_ovr_replication_matrix_500epochs.png'")

# ================= 2. TRAINING HISTORY PLOTS (ACCURACY & LOSS) =================
print("\n📊 GENERATING TRAINING HISTORY PLOTS FOR ALL CLASSES...")

# Create a large grid figure (8 rows, 2 columns)
fig, axes = plt.subplots(nrows=NUM_CLASSES, ncols=2, figsize=(15, 4 * NUM_CLASSES))
fig.suptitle(f'Training History per OVR Model - {EPOCHS} Epochs', fontsize=16, y=1.01)

epochs_range = range(1, EPOCHS + 1)

for i, target_class in enumerate(unique_classes):
    hist = all_histories[target_class]
    
    # Plot Accuracy (Left Column)
    axes[i, 0].plot(epochs_range, hist['accuracy'], label='Train Accuracy', color='blue')
    axes[i, 0].plot(epochs_range, hist['val_accuracy'], label='Val Accuracy', color='orange')
    axes[i, 0].set_title(f'[{target_class.upper()}] Model Accuracy')
    axes[i, 0].set_xlabel('Epoch')
    axes[i, 0].set_ylabel('Accuracy')
    axes[i, 0].legend(loc='lower right')
    axes[i, 0].grid(True, linestyle='--', alpha=0.6)
    
    # Plot Loss (Right Column)
    axes[i, 1].plot(epochs_range, hist['loss'], label='Train Loss', color='blue')
    axes[i, 1].plot(epochs_range, hist['val_loss'], label='Val Loss', color='orange')
    axes[i, 1].set_title(f'[{target_class.upper()}] Model Loss')
    axes[i, 1].set_xlabel('Epoch')
    axes[i, 1].set_ylabel('Loss')
    axes[i, 1].legend(loc='upper right')
    axes[i, 1].grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('catak_ovr_training_history_500epochs.png', dpi=300, bbox_inches='tight')
print("🖼️ History Plots saved to 'catak_ovr_training_history_500epochs.png'")

print(f"\n⏱️ Total time: {(time.time() - total_start)/60:.1f} minutes.")