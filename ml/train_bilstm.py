"""Train Deep Learning Model 5: Bidirectional LSTM (PyTorch) with multi-seed evaluation."""

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.config import (
    BILSTM_CONFIG,
    MODELS_DIR,
    PRIMARY_SEED,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    SEEDS,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize_simple(text: str) -> list[str]:
    return str(text).lower().split()


class Vocabulary:
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, max_vocab: int = 20000):
        self.max_vocab = max_vocab
        self.word2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}

    def fit(self, texts: list[str]) -> "Vocabulary":
        counter = Counter()
        for t in texts:
            counter.update(tokenize_simple(t))
        for word, _ in counter.most_common(self.max_vocab - 2):
            self.word2idx[word] = len(self.word2idx)
        return self

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.word2idx.get(tok, 1) for tok in tokenize_simple(text)[:max_len]]
        if len(ids) < max_len:
            ids.extend([0] * (max_len - len(ids)))
        return ids

    def __len__(self) -> int:
        return len(self.word2idx)


class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray, vocab: Vocabulary, max_len: int):
        self.x = torch.tensor([vocab.encode(t, max_len) for t in texts], dtype=torch.long)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


class BiLSTMClassifier(nn.Module):
    """2-layer Bidirectional LSTM with combined mean+max pooling and additive attention."""

    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_drop = nn.Dropout(dropout * 0.5)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids != 0).float()  # (B, T)
        emb = self.embed_drop(self.embedding(input_ids))
        out, _ = self.lstm(emb)  # (B, T, 2H)

        # Attention pooling
        attn_scores = self.attn(out).squeeze(-1)  # (B, T)
        attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
        attn_pool = (out * attn_weights).sum(dim=1)  # (B, 2H)

        # Masked max pooling
        masked_out = out.masked_fill(mask.unsqueeze(-1) == 0, -1e9)
        max_pool = masked_out.max(dim=1).values  # (B, 2H)

        feats = torch.cat([attn_pool, max_pool], dim=1)  # (B, 4H)
        return self.head(feats)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, np.ndarray]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * len(y)
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_labels.append(y.cpu().numpy())
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    avg_loss = total_loss / len(labels)
    macro_f1 = float(f1_score(labels, preds, average="macro"))
    return avg_loss, macro_f1, preds


def train_one_seed(seed: int, train_df: pd.DataFrame, val_df: pd.DataFrame, vocab: Vocabulary, device: torch.device) -> dict:
    set_seed(seed)
    cfg = BILSTM_CONFIG

    tr_ds = TextDataset(train_df["text_minimal"].fillna("").tolist(), train_df["label"].astype(int).to_numpy(), vocab, cfg["max_len"])
    val_ds = TextDataset(val_df["text_minimal"].fillna("").tolist(), val_df["label"].astype(int).to_numpy(), vocab, cfg["max_len"])

    tr_loader = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"] * 2, shuffle=False)

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    no_improve = 0
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        tr_loss_sum = 0.0
        n_seen = 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(y)
            n_seen += len(y)

        tr_loss = tr_loss_sum / n_seen
        val_loss, val_f1, _ = evaluate(model, val_loader, device)
        scheduler.step(val_f1)
        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_macro_f1": round(val_f1, 4),
        })
        print(f"  [BiLSTM seed={seed}] epoch {epoch:02d}/{cfg['epochs']} | tr_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | val_macro_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg["patience"]:
                print(f"  [BiLSTM seed={seed}] Early stopping at epoch {epoch}.")
                break

    train_sec = time.perf_counter() - t0
    if seed == PRIMARY_SEED:
        save_dir = MODELS_DIR / "bilstm"
        save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = save_dir / "bilstm_best.pt"
        torch.save({
            "state_dict": best_state,
            "config": cfg,
            "vocab_word2idx": vocab.word2idx,
            "vocab_size": len(vocab),
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
        }, ckpt_path)

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(float(best_f1), 4),
        "train_sec": round(float(train_sec), 3),
        "history": history,
        "device": str(device),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_bilstm] Using device: {device}")

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")

    vocab = Vocabulary(max_vocab=BILSTM_CONFIG["max_vocab"]).fit(train_df["text_minimal"].fillna("").tolist())
    print(f"[train_bilstm] Vocab size: {len(vocab)}")

    results = []
    for seed in SEEDS:
        res = train_one_seed(seed, train_df, val_df, vocab, device)
        results.append(res)

    f1s = [r["best_val_macro_f1"] for r in results]
    ckpt_path = MODELS_DIR / "bilstm" / "bilstm_best.pt"
    summary = {
        "model_id": "bilstm",
        "config": BILSTM_CONFIG,
        "preprocessing": "minimal",
        "device": str(device),
        "vocab_size": len(vocab),
        "primary_seed": PRIMARY_SEED,
        "seed_results": results,
        "val_macro_f1_mean": round(float(np.mean(f1s)), 4),
        "val_macro_f1_std": round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else 0.0,
        "primary_train_sec": next(r["train_sec"] for r in results if r["seed"] == PRIMARY_SEED),
        "model_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 3),
    }

    out_path = RESULTS_DIR / "bilstm_training_log.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[train_bilstm] Done. val_macro_f1={summary['val_macro_f1_mean']} ± {summary['val_macro_f1_std']} -> {out_path}")


if __name__ == "__main__":
    main()
