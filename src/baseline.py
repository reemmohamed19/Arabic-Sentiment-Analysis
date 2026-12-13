"""Reusable BiLSTM model definition and inference helpers for the demo/evaluation."""

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

LABEL_NAMES = ["Negative", "Positive"]
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")
_TATWEEL = "\u0640"


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clean_text(text):
    """Apply the same heavy Arabic normalization used to build `lstm_text`."""
    text = str(text)
    text = _DIACRITICS.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = re.sub(r"[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def encode_text(text, vocab, unk_token=UNK_TOKEN):
    unk_idx = vocab.get(unk_token, 1)
    return [vocab.get(word, unk_idx) for word in str(text).split()]


def pad_sequence(sequence, max_len=100, pad_idx=0):
    truncated = list(sequence[:max_len])
    return truncated + [pad_idx] * (max_len - len(truncated))


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM sentiment classifier matching `notebooks/02_bilstm_baseline.ipynb`."""

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=128,
        num_classes=2,
        dropout=0.3,
        pad_idx=0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=self.pad_idx,
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids):
        lengths = (input_ids != self.pad_idx).sum(dim=1).cpu().clamp(min=1)
        embedded = self.embedding(input_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        combined = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(self.dropout(combined))


def load_baseline_model(model_dir, device=None, vocab_path=None):
    """Load saved BiLSTM weights, vocabulary, and config from `results/baseline` (or an experiment dir)."""
    device = device or get_device()
    model_dir = Path(model_dir)

    with open(model_dir / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)

    v_path = Path(vocab_path) if vocab_path is not None else model_dir / "vocab.json"
    with open(v_path, encoding="utf-8") as f:
        vocab = json.load(f)

    weights_path = model_dir / "bilstm_model.pth"
    if not weights_path.exists():
        weights_path = model_dir / "model.pth"

    pad_idx = vocab.get(PAD_TOKEN, 0)
    model = BiLSTMClassifier(
        vocab_size=cfg["vocab_size"],
        embedding_dim=cfg["embedding_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_classes=cfg.get("num_classes", 2),
        dropout=cfg["dropout"],
        pad_idx=pad_idx,
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval(), vocab, cfg


@torch.no_grad()
def predict_texts(model, vocab, texts, cfg, device=None, preprocess=True, batch_size=64):
    """Return `[prob_negative, prob_positive]` array of shape `(len(texts), 2)`."""
    texts = list(texts)
    num_classes = cfg.get("num_classes", 2)
    if not texts:
        return np.empty((0, num_classes), dtype=np.float32)

    device = device or next(model.parameters()).device
    pad_idx = vocab.get(PAD_TOKEN, 0)
    max_len = cfg["max_len"]

    encoded = []
    for text in texts:
        cleaned = clean_text(text) if preprocess else str(text)
        encoded.append(pad_sequence(encode_text(cleaned, vocab), max_len=max_len, pad_idx=pad_idx))

    x = torch.tensor(encoded, dtype=torch.long)
    probs = []
    model.eval()
    for start in range(0, len(x), batch_size):
        batch = x[start : start + batch_size].to(device)
        logits = model(batch)
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)