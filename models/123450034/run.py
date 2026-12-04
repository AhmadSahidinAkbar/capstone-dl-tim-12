"""Transfer Learning dan ablation protokol data."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data
from src.common import manifest, split

NIM = "123450034"
JALUR = "tl"


def latih_dan_prediksi(seed: int, protokol: str):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    if protokol == "sebelum":
        Xtr, ytr, Xva, yva, _, _ = data.muat(
            standar=True, geser_isyarat=0, kontinu=False
        )
    else:
        Xtr, ytr, Xva, yva, _, _ = data.muat(
            standar=True, geser_isyarat=2, kontinu=True
        )

    def ke_tensor(X):
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.reshape(len(arr), 1, 64, -1)
        elif arr.ndim == 3:
            arr = arr[:, np.newaxis, :, :]
        arr = np.repeat(arr, 3, axis=1)
        return torch.tensor(arr, dtype=torch.float32)

    X_train = ke_tensor(Xtr)
    y_train = torch.tensor(np.asarray(ytr, dtype=np.int64), dtype=torch.long)
    X_val = ke_tensor(Xva)

    class AudioTransferClassifier(nn.Module):
        def __init__(self, num_classes=10):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.classifier = nn.Sequential(
                nn.Linear(64 * 4 * 4, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(128, num_classes),
            )

        def forward(self, x):
            x = self.features(x)
            return self.classifier(torch.flatten(x, 1))

    model = AudioTransferClassifier()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0005, weight_decay=1e-4
    )

    model.train()
    for _ in range(5):
        perm = np.random.permutation(len(X_train))
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            optimizer.zero_grad()
            loss = F.cross_entropy(model(X_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = model(X_val).argmax(1).cpu().numpy()

    return pred, np.asarray(yva)


def hitung_metrik(y, pred):
    y = np.asarray(y).astype(np.int64).ravel()
    pred = np.asarray(pred).astype(np.int64).ravel()

    if len(y) != len(pred):
        raise ValueError(
            f"Jumlah label ({len(y)}) dan prediksi ({len(pred)}) berbeda"
        )

    acc = float((y == pred).mean())
    kelas = np.unique(np.concatenate([y, pred]))
    skor_f1 = []

    for c in kelas:
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        skor_f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)

    return {
        "val_acc": round(acc, 6),
        "val_macro_f1": round(float(np.mean(skor_f1)), 6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument(
        "--protokol", choices=["sebelum", "sesudah"], default="sesudah"
    )
    ap.add_argument(
        "--final", action="store_true",
        help="Tidak digunakan untuk ablation Sprint 2"
    )
    a = ap.parse_args()

    if a.final:
        ap.error("Jangan gunakan --final pada pengujian ablation Sprint 2")

    mulai = time.time()
    pred, y_val = latih_dan_prediksi(a.seed, a.protokol)
    durasi = time.time() - mulai

    metrik = hitung_metrik(y_val, pred)

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / f"pred_val_{a.protokol}.npy", pred)

    hasil = {
        "metrik": metrik,
        "seed": int(a.seed),
        "data_hash": manifest.data_hash(f"split:{split.SEED_SPLIT}".encode()),
        "perangkat": a.perangkat,
        "model": JALUR,
        "n_val": int(len(y_val)),
        "n_test": 0,
        "durasi_detik": round(durasi, 2),
        "protokol_ablation": a.protokol,
    }

    berkas = out / f"metrics_{a.protokol}.json"
    berkas.write_text(
        json.dumps(hasil, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(hasil, indent=2, ensure_ascii=False))
    print(f"Hasil disimpan: {berkas.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
