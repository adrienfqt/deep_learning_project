"""
Deep Learning models for SMS spam detection: Bidirectional LSTM and CNN-LSTM.

Architecture justification:
  SMS messages are variable-length TOKEN SEQUENCES where word ORDER matters
  (e.g., "free" alone ≠ "not free"). RNN-based models naturally encode this
  temporal structure. A Bidirectional LSTM reads the sequence forward AND
  backward, capturing context from both directions — critical for short,
  dense spam messages. LSTM gates (input/forget/output) mitigate the
  vanishing-gradient problem that plagues vanilla RNNs.

FOUQUET Adrien
"""
import time
import numpy as np
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
)
from sklearn.utils.class_weight import compute_class_weight

# ── Shared constants ─────────────────────────────────────────────────────────
VOCAB_SIZE = 10_000
MAX_LEN = 150
EMBEDDING_DIM = 128


# ── Tokenizer helpers ────────────────────────────────────────────────────────

def build_tokenizer(texts, vocab_size: int = VOCAB_SIZE) -> Tokenizer:
    """Fit a Keras Tokenizer on training texts."""
    tok = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tok.fit_on_texts(texts)
    return tok


def encode_texts(tokenizer: Tokenizer, texts, max_len: int = MAX_LEN) -> np.ndarray:
    """Convert a list of texts to zero-padded integer sequences."""
    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")


def save_tokenizer(tok: Tokenizer, path: str):
    joblib.dump(tok, path)
    print(f"Tokenizer saved: {path}")


def load_tokenizer(path: str) -> Tokenizer:
    tok = joblib.load(path)
    print(f"Tokenizer loaded: {path}")
    return tok


# ── BiLSTM model ─────────────────────────────────────────────────────────────

def build_bilstm(
    vocab_size: int = VOCAB_SIZE,
    embedding_dim: int = EMBEDDING_DIM,
    max_len: int = MAX_LEN,
    lstm_units: int = 64,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """
    Bidirectional LSTM classifier.

    Anti-vanishing-gradient measures:
      - LSTM gating (by design)
      - BatchNormalization after each recurrent layer
      - Gradient clipping via clipnorm in Adam
      - Dropout for regularization (prevents over-fitting on 5k samples)
    """
    inputs = keras.Input(shape=(max_len,), name="token_ids")

    # Trainable word embeddings
    x = layers.Embedding(vocab_size, embedding_dim,
                         input_length=max_len, name="embedding")(inputs)
    x = layers.SpatialDropout1D(dropout_rate)(x)

    # First BiLSTM — returns full sequence for the next layer
    x = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=True,
                    dropout=dropout_rate, recurrent_dropout=0.1),
        name="bilstm_1",
    )(x)
    x = layers.BatchNormalization()(x)   # stabilizes gradient flow

    # Second BiLSTM — returns last hidden state
    x = layers.Bidirectional(
        layers.LSTM(lstm_units // 2, dropout=dropout_rate,
                    recurrent_dropout=0.1),
        name="bilstm_2",
    )(x)
    x = layers.BatchNormalization()(x)

    # Classification head
    x = layers.Dense(64, activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="spam_prob")(x)

    model = keras.Model(inputs, outputs, name="BiLSTM_SpamDetector")

    optimizer = keras.optimizers.Adam(
        learning_rate=learning_rate,
        clipnorm=1.0,   # gradient clipping prevents exploding gradients
    )
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


# ── CNN-LSTM hybrid ──────────────────────────────────────────────────────────

def build_cnn_lstm(
    vocab_size: int = VOCAB_SIZE,
    embedding_dim: int = EMBEDDING_DIM,
    max_len: int = MAX_LEN,
    filters: int = 128,
    kernel_size: int = 3,
    lstm_units: int = 64,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """
    CNN extracts local n-gram feature maps; LSTM integrates them sequentially.
    Useful comparison point: CNN is faster, LSTM is more context-aware.
    """
    inputs = keras.Input(shape=(max_len,), name="token_ids")
    x = layers.Embedding(vocab_size, embedding_dim,
                         input_length=max_len)(inputs)
    x = layers.SpatialDropout1D(dropout_rate)(x)

    x = layers.Conv1D(filters, kernel_size, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.LSTM(lstm_units, dropout=dropout_rate)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs, name="CNN_LSTM_SpamDetector")
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


# ── Training helpers ─────────────────────────────────────────────────────────

def get_class_weights(y_train: np.ndarray) -> dict:
    """Compute balanced class weights to counter the ham/spam imbalance."""
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    return dict(zip(classes, weights))


def get_callbacks(model_path: str, monitor: str = "val_auc") -> list:
    return [
        EarlyStopping(
            monitor=monitor, mode="max",
            patience=5, restore_best_weights=True, verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=3, min_lr=1e-6, verbose=1,
        ),
        ModelCheckpoint(
            model_path, monitor=monitor, mode="max",
            save_best_only=True, verbose=0,
        ),
    ]


def train_model(
    model: keras.Model,
    X_train,
    y_train,
    X_val,
    y_val,
    model_path: str,
    epochs: int = 30,
    batch_size: int = 64,
    use_class_weights: bool = True,
):
    """Train with callbacks and optional class weighting; return history."""
    class_weight = get_class_weights(y_train) if use_class_weights else None
    t0 = time.perf_counter()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=get_callbacks(model_path),
        class_weight=class_weight,
        verbose=1,
    )
    elapsed = time.perf_counter() - t0
    print(f"\nTraining time: {elapsed:.1f}s")
    return history, elapsed
