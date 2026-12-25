"""Train Deep Learning Model 6: DistilBERT fine-tuning (HuggingFace Transformers + PyTorch)."""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.config import (
    DISTILBERT_CONFIG,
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


class HFDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray, tokenizer, max_len: int):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def evaluate(model, loader: DataLoader, device: torch.device, use_amp: bool) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(**batch, labels=labels)
            total_loss += float(outputs.loss.item()) * len(labels)
            preds = outputs.logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.cpu().numpy())
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    return total_loss / len(labels), float(f1_score(labels, preds, average="macro"))


def train_one_seed(seed: int, train_df: pd.DataFrame, val_df: pd.DataFrame, tokenizer, device: torch.device) -> dict:
    set_seed(seed)
    cfg = DISTILBERT_CONFIG
    use_amp = device.type == "cuda"

    tr_ds = HFDataset(train_df["text_minimal"].fillna("").tolist(), train_df["label"].astype(int).to_numpy(), tokenizer, cfg["max_len"])
    val_ds = HFDataset(val_df["text_minimal"].fillna("").tolist(), val_df["label"].astype(int).to_numpy(), tokenizer, cfg["max_len"])

    tr_loader = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["eval_batch_size"], shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(cfg["model_name"], num_labels=2, local_files_only=True).to(device)
    model.config.use_kernels = False
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total_steps = len(tr_loader) * cfg["epochs"]
    warmup_steps = int(total_steps * cfg["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        tr_loss_sum = 0.0
        n_seen = 0
        for batch in tr_loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(**batch, labels=labels)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            tr_loss_sum += float(loss.item()) * len(labels)
            n_seen += len(labels)

        tr_loss = tr_loss_sum / n_seen
        val_loss, val_f1 = evaluate(model, val_loader, device, use_amp)
        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_macro_f1": round(val_f1, 4),
        })
        print(f"  [DistilBERT seed={seed}] epoch {epoch}/{cfg['epochs']} | tr_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | val_macro_f1={val_f1:.4f}", flush=True)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            if seed == PRIMARY_SEED:
                save_dir = MODELS_DIR / "distilbert"
                save_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(save_dir)
                tokenizer.save_pretrained(save_dir)

    train_sec = time.perf_counter() - t0
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(float(best_f1), 4),
        "train_sec": round(float(train_sec), 3),
        "history": history,
        "device": str(device),
        "amp_fp16": use_amp,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_distilbert] Using device: {device}", flush=True)

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_CONFIG["model_name"], local_files_only=True)

    results = []
    for seed in SEEDS:
        res = train_one_seed(seed, train_df, val_df, tokenizer, device)
        results.append(res)

    f1s = [r["best_val_macro_f1"] for r in results]
    save_dir = MODELS_DIR / "distilbert"
    dir_size_mb = sum(p.stat().st_size for p in save_dir.rglob("*") if p.is_file()) / (1024 * 1024)

    summary = {
        "model_id": "distilbert",
        "config": DISTILBERT_CONFIG,
        "preprocessing": "minimal",
        "device": str(device),
        "primary_seed": PRIMARY_SEED,
        "seed_results": results,
        "val_macro_f1_mean": round(float(np.mean(f1s)), 4),
        "val_macro_f1_std": round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else 0.0,
        "primary_train_sec": next(r["train_sec"] for r in results if r["seed"] == PRIMARY_SEED),
        "model_size_mb": round(dir_size_mb, 3),
    }

    out_path = RESULTS_DIR / "distilbert_training_log.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[train_distilbert] Done. val_macro_f1={summary['val_macro_f1_mean']} ± {summary['val_macro_f1_std']} -> {out_path}")


if __name__ == "__main__":
    main()
