"""
Data loading, cleaning, and feature engineering for SMS Spam Detection.
FOUQUET Adrien
"""
import re
import string
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


def load_dataset(filepath: str) -> pd.DataFrame:
    """Load and clean raw CSV — keeps only label and message columns."""
    df = pd.read_csv(filepath, encoding="latin-1", usecols=[0, 1])
    df.columns = ["label", "message"]
    df = df.dropna(subset=["label", "message"])
    df = df.drop_duplicates(subset=["message"])
    df = df.reset_index(drop=True)
    return df


def clean_text(text: str, remove_stopwords: bool = True, stem: bool = False) -> str:
    """
    Normalize a single SMS message:
    - lowercase, remove URLs/numbers/punctuation/extra spaces
    - optionally remove stopwords and apply stemming
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()

    if remove_stopwords or stem:
        tokens = word_tokenize(text)
        if remove_stopwords:
            stop_words = set(stopwords.words("english"))
            tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
        if stem:
            stemmer = PorterStemmer()
            tokens = [stemmer.stem(t) for t in tokens]
        text = " ".join(tokens)

    return text


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hand-crafted statistical features that discriminate spam from ham."""
    df = df.copy()
    df["message_length"] = df["message"].apply(len)
    df["word_count"] = df["message"].apply(lambda x: len(str(x).split()))
    df["char_count"] = df["message"].apply(lambda x: len(str(x).replace(" ", "")))
    df["capital_ratio"] = df["message"].apply(
        lambda x: sum(1 for c in str(x) if c.isupper()) / max(len(str(x)), 1)
    )
    df["digit_count"] = df["message"].apply(lambda x: sum(c.isdigit() for c in str(x)))
    df["exclamation_count"] = df["message"].apply(lambda x: str(x).count("!"))
    df["url_count"] = df["message"].apply(
        lambda x: len(re.findall(r"http\S+|www\S+", str(x), re.I))
    )
    df["currency_count"] = df["message"].apply(
        lambda x: len(re.findall(r"[£$€¥]", str(x)))
    )
    df["cleaned_message"] = df["message"].apply(clean_text)
    return df


def encode_labels(df: pd.DataFrame) -> tuple:
    """Encode ham=0, spam=1. Returns (df_with_encoded_col, label_encoder)."""
    le = LabelEncoder()
    df = df.copy()
    df["label_enc"] = le.fit_transform(df["label"])
    return df, le


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
) -> tuple:
    """
    Stratified split into train / validation / test sets.
    Returns: X_train, X_val, X_test, y_train, y_val, y_test
    """
    X = df["cleaned_message"]
    y = df["label_enc"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    # val_size is expressed as a fraction of the original dataset
    relative_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=relative_val,
        random_state=random_state,
        stratify=y_train,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def get_dataset_stats(df: pd.DataFrame) -> dict:
    """Return a summary dict of dataset statistics."""
    return {
        "total_samples": len(df),
        "spam_count": (df["label"] == "spam").sum(),
        "ham_count": (df["label"] == "ham").sum(),
        "spam_ratio": (df["label"] == "spam").mean(),
        "avg_length_spam": df.loc[df["label"] == "spam", "message"].apply(len).mean(),
        "avg_length_ham": df.loc[df["label"] == "ham", "message"].apply(len).mean(),
        "duplicates_removed": False,
        "null_values": df.isnull().sum().sum(),
    }
