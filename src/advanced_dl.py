"""
Advanced Deep Learning — Custom Transformer encoder for SMS spam detection.

Technology justification:
  Transformers replaced RNNs as the dominant NLP architecture because
  self-attention computes pairwise token interactions in O(n²) — parallel,
  no hidden-state bottleneck. For spam detection, attention heads can
  specialise: one may focus on currency/prize keywords, another on
  exclamation patterns. LayerNorm + residual connections replace BatchNorm
  for NLP (stable under variable-length sequences).

  This is a FROM-SCRATCH implementation (no HuggingFace dependency),
  demonstrating mastery of the "Attention Is All You Need" architecture.

FOUQUET Adrien
"""
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ── Multi-Head Self-Attention ────────────────────────────────────────────────

class MultiHeadSelfAttention(layers.Layer):
    """
    Scaled dot-product multi-head self-attention.
    Complexity: O(seq_len² · embed_dim) — the key trade-off vs. LSTM.
    """

    def __init__(self, embed_dim: int, num_heads: int, **kwargs):
        super().__init__(**kwargs)
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.Wq = layers.Dense(embed_dim, use_bias=False)
        self.Wk = layers.Dense(embed_dim, use_bias=False)
        self.Wv = layers.Dense(embed_dim, use_bias=False)
        self.Wo = layers.Dense(embed_dim)

    def _split_heads(self, x, batch_size: int):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.head_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])   # (B, H, T, D_h)

    def call(self, inputs, training=False):
        B = tf.shape(inputs)[0]

        q = self._split_heads(self.Wq(inputs), B)
        k = self._split_heads(self.Wk(inputs), B)
        v = self._split_heads(self.Wv(inputs), B)

        scale = tf.cast(self.head_dim, tf.float32) ** -0.5
        scores = tf.matmul(q, k, transpose_b=True) * scale   # (B, H, T, T)
        weights = tf.nn.softmax(scores, axis=-1)

        context = tf.matmul(weights, v)                       # (B, H, T, D_h)
        context = tf.transpose(context, perm=[0, 2, 1, 3])   # (B, T, H, D_h)
        context = tf.reshape(context, (B, -1, self.embed_dim))
        return self.Wo(context)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"embed_dim": self.embed_dim, "num_heads": self.num_heads})
        return cfg


# ── Transformer Encoder Block ────────────────────────────────────────────────

class TransformerBlock(layers.Layer):
    """
    Pre-LN Transformer block:  LayerNorm → Sub-layer → Residual
    (more stable training than post-LN, especially for small datasets)
    """

    def __init__(self, embed_dim: int, num_heads: int,
                 ff_dim: int, dropout_rate: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),  # GELU: smoother than ReLU
            layers.Dense(embed_dim),
        ])
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout_rate)
        self.drop2 = layers.Dropout(dropout_rate)
        # store for get_config
        self._embed_dim = embed_dim
        self._num_heads = num_heads
        self._ff_dim = ff_dim
        self._dropout_rate = dropout_rate

    def call(self, x, training=False):
        # Attention sub-layer with residual
        attn_out = self.attn(self.ln1(x), training=training)
        x = x + self.drop1(attn_out, training=training)
        # FFN sub-layer with residual
        ffn_out = self.ffn(self.ln2(x))
        x = x + self.drop2(ffn_out, training=training)
        return x

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "embed_dim": self._embed_dim,
            "num_heads": self._num_heads,
            "ff_dim": self._ff_dim,
            "dropout_rate": self._dropout_rate,
        })
        return cfg


# ── Sinusoidal Positional Encoding ───────────────────────────────────────────

class PositionalEncoding(layers.Layer):
    """
    Fixed sinusoidal PE from "Attention Is All You Need" (Vaswani et al., 2017).
    Injects position information that self-attention itself discards.
    """

    def __init__(self, max_len: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.embed_dim = embed_dim

        pos = np.arange(max_len)[:, np.newaxis]
        i = np.arange(embed_dim)[np.newaxis, :]
        angles = pos / np.power(10_000, (2 * (i // 2)) / embed_dim)
        angles[:, 0::2] = np.sin(angles[:, 0::2])
        angles[:, 1::2] = np.cos(angles[:, 1::2])
        self._pe = tf.cast(angles[np.newaxis, :, :], tf.float32)  # (1, T, D)

    def call(self, inputs):
        seq_len = tf.shape(inputs)[1]
        return inputs + self._pe[:, :seq_len, :]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"max_len": self.max_len, "embed_dim": self.embed_dim})
        return cfg


# ── Full Transformer Classifier ───────────────────────────────────────────────

def build_transformer(
    vocab_size: int = 10_000,
    max_len: int = 150,
    embed_dim: int = 64,
    num_heads: int = 4,
    ff_dim: int = 128,
    num_blocks: int = 2,
    dropout_rate: float = 0.1,
    learning_rate: float = 5e-4,
) -> keras.Model:
    """
    Encoder-only Transformer for binary classification.

    Hyperparameter choices:
      embed_dim=64  → small enough to train on ~4k examples without overfitting
      num_heads=4   → each head attends to different spam signal patterns
      ff_dim=128    → 2× embed_dim, standard FFN expansion ratio
      num_blocks=2  → shallow stack sufficient for short SMS texts
      GELU          → differentiable approximation of ReLU, preferred in Transformers
      clipnorm      → guards against exploding gradients on early epochs
    """
    inputs = keras.Input(shape=(max_len,), name="token_ids")

    # Token embeddings + positional encoding
    x = layers.Embedding(vocab_size, embed_dim, name="token_emb")(inputs)
    x = PositionalEncoding(max_len, embed_dim, name="pos_enc")(x)
    x = layers.Dropout(dropout_rate)(x)

    # Stack of Transformer encoder blocks
    for i in range(num_blocks):
        x = TransformerBlock(
            embed_dim, num_heads, ff_dim, dropout_rate,
            name=f"transformer_{i}",
        )(x)

    # Aggregate over the sequence dimension
    x = layers.GlobalAveragePooling1D(name="pooling")(x)
    x = layers.LayerNormalization()(x)

    # Classifier head
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="spam_prob")(x)

    model = keras.Model(inputs, outputs, name="Transformer_SpamDetector")

    optimizer = keras.optimizers.Adam(
        learning_rate=learning_rate,
        clipnorm=1.0,
        beta_1=0.9,
        beta_2=0.98,   # slightly higher β₂ as recommended for Transformers
        epsilon=1e-9,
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


# ── Training helper ───────────────────────────────────────────────────────────

CUSTOM_OBJECTS = {
    "MultiHeadSelfAttention": MultiHeadSelfAttention,
    "TransformerBlock": TransformerBlock,
    "PositionalEncoding": PositionalEncoding,
}


def load_transformer(path: str) -> keras.Model:
    return keras.models.load_model(path, custom_objects=CUSTOM_OBJECTS)
