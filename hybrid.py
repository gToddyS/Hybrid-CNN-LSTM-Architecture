import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ================= CONFIGURATION: ADVANCED MULTICLASS HYBRID (CNN-LSTM) =================
DATA_FILE = 'all_analysis_data.txt'
LABELS_FILE = 'labels.csv'

# Hyperparameters Optimized for Maximum Performance:
MAX_NB_WORDS = 5000       
MAX_SEQUENCE_LENGTH = 1000 # CNNs benefit from broader context (longer sequences)
EMBEDDING_DIM = 128        # Richer vectors to capture complex API behaviors
LSTM_UNITS = 128           
DROPOUT_RATE = 0.3         
EPOCHS = 100               # FIXED: Will run exactly 100 epochs
BATCH_SIZE = 64

# Callbacks Tuning
REDUCE_LR_PATIENCE = 15    # Will wait 15 epochs before reducing learning rate, but WILL NOT STOP training
# ========================================================================================

# 1. GPU SETUP
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# Function to remove consecutive API call loops (Noise Reduction)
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
    print("❌ File not found. Please check your dataset files.")
    exit()

# 3. GLOBAL PRE-PROCESSING
print("\n⚙️ Tokenizing and preparing data...")
label_encoder = LabelEncoder()
Y_encoded = label_encoder.fit_transform(labels_text)
unique_classes = label_encoder.classes_
NUM_CLASSES = len(unique_classes)
print(f"Classes ({NUM_CLASSES}): {unique_classes}")

tokenizer = Tokenizer(num_words=MAX_NB_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(sequences)
X_seq = tokenizer.texts_to_sequences(sequences)
X_processed = pad_sequences(X_seq, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')

# 80/20 Split WITH STRATIFICATION (Crucial for imbalanced datasets)
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, Y_encoded, test_size=0.2, random_state=42, stratify=Y_encoded
)

# --- THE SECRET SAUCE: CLASS WEIGHTS ---
class_weights_array = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
class_weights_dict = dict(zip(np.unique(y_train), class_weights_array))

print("\n⚖️ CALCULATED CLASS WEIGHTS:")
for idx, weight in class_weights_dict.items():
    print(f"   {unique_classes[idx]}: {weight:.2f}")

# 4. BUILDING THE "SUPER HYBRID" MODEL (CNN + BiLSTM Multiclass)
print("\n🏗️ Building Final Proposed Model...")

model = models.Sequential(name="Proposed_CNN_BiLSTM_Model")

# Embedding Layer
model.add(layers.Embedding(input_dim=MAX_NB_WORDS, 
                           output_dim=EMBEDDING_DIM, 
                           input_length=MAX_SEQUENCE_LENGTH,
                           name="Embedding_Layer"))

# --- CNN Block 1 (Coarse Spatial Extraction) ---
model.add(layers.Conv1D(filters=128, kernel_size=5, activation='relu', padding='same', name="Conv1D_Block_1"))
model.add(layers.MaxPooling1D(pool_size=2, name="MaxPool_Block_1"))
model.add(layers.BatchNormalization(name="BatchNorm_Block_1")) 

# --- CNN Block 2 (Fine Spatial Extraction) ---
model.add(layers.Conv1D(filters=256, kernel_size=3, activation='relu', padding='same', name="Conv1D_Block_2"))
model.add(layers.MaxPooling1D(pool_size=2, name="MaxPool_Block_2"))
model.add(layers.BatchNormalization(name="BatchNorm_Block_2"))

# --- RNN Block (Temporal Extraction) ---
model.add(layers.Bidirectional(layers.LSTM(LSTM_UNITS, dropout=DROPOUT_RATE), name="Bidirectional_LSTM"))

# --- Classification Block ---
model.add(layers.Dense(64, activation='relu', name="Dense_Hidden"))
model.add(layers.Dropout(0.4, name="Dropout_Regularization"))

# Softmax for pure Multiclass probability distribution
model.add(layers.Dense(NUM_CLASSES, activation='softmax', name="Dense_Output"))

# Optimizer with a steady learning rate
opt = tf.keras.optimizers.Adam(learning_rate=0.001)
model.compile(loss='sparse_categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
model.summary()

# 5. TRAINING PHASE
print(f"\n🔥 STARTING UNINTERRUPTED HYBRID MODEL TRAINING ({EPOCHS} EPOCHS)...")
start_time = time.time()

# Only keeping the Learning Rate reduction callback. NO EARLY STOPPING.
reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', 
                                        factor=0.5, 
                                        patience=REDUCE_LR_PATIENCE, 
                                        min_lr=0.00001)

history = model.fit(X_train, y_train, 
                    epochs=EPOCHS, 
                    batch_size=BATCH_SIZE, 
                    validation_data=(X_test, y_test),
                    class_weight=class_weights_dict, 
                    callbacks=[reduce_lr], # Removed early_stop from here
                    verbose=1)

print(f"\n⏱️ Total Training Time: {(time.time() - start_time)/60:.1f} minutes")
print(f"\n📊 Final Validation Accuracy (Epoch {EPOCHS}): {history.history['val_accuracy'][-1]*100:.2f}%")

# 6. GENERATING REPORTS
print("\n🏁 GENERATING EVALUATION REPORTS...")
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\n--- FINAL CLASSIFICATION REPORT (PROPOSED CNN-LSTM - 100 EPOCHS UNINTERRUPTED) ---")
print(classification_report(y_test, y_pred, target_names=unique_classes))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=unique_classes, yticklabels=unique_classes)
plt.title(f'Confusion Matrix: Proposed Hybrid CNN-LSTM ({EPOCHS} Epochs)')
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.tight_layout()
plt.savefig('proposed_hybrid_model_results_100epochs_forced.png', dpi=300)
print("🖼️ Matrix successfully saved as 'proposed_hybrid_model_results_100epochs_forced.png'")

# Save the complete trained model
model.save('proposed_hybrid_model_100epochs_forced.keras')
print("💾 Model successfully saved as 'proposed_hybrid_model_100epochs_forced.keras'")