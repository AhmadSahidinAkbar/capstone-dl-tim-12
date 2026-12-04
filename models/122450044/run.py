"""Jalur CNN (Jaringan Konvolusi) — Ahmad (122450044) | Sprint 2 #23.

Contoh menjalankan:
    python models/122450044/run.py --seed 1
    python models/122450044/run.py --seed 1 --geser 0
    python models/122450044/run.py --seed 1 --augmentasi kipas_geser
    python models/122450044/run.py --seed 1 --pooling cepat
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = "122450044"
JALUR = "cnn"

def muat_data_sprint2(geser: int, laju: str):
    kontinu = (laju == "efektif")
    Xtr, ytr, Xva, yva, Xte, yte = data.muat(standar=True, geser_isyarat=geser, kontinu=kontinu)
    b = data.bagian(geser_isyarat=geser, kontinu=kontinu)
    c = b["c"]
    kipas_tr = c["kipas"][b["latih"]]
    kipas_va = c["kipas"][b["val"]]
    return Xtr, ytr, Xva, yva, Xte, kipas_tr, kipas_va


def augmentasi_kipas_geser(X: np.ndarray, y: np.ndarray, kipas: np.ndarray, seed: int):
    """Augmentasi N1: geser waktu ringan (+/-3 frame) + campuran bising kipas 255 pada data latih saja."""
    rng = np.random.default_rng(seed)
    X_list = [X]
    y_list = [y]
    # Estimasi profil bising kipas 255 dari selisih rata-rata spektrum kipas 255 vs kipas 0
    m255 = (kipas == 255)
    m0 = (kipas == 0)
    if np.any(m255) and np.any(m0):
        profil_kipas = (X[m255].mean(axis=0, keepdims=True) - X[m0].mean(axis=0, keepdims=True))
    else:
        profil_kipas = np.zeros((1,) + X.shape[1:], dtype=np.float32)

    X_aug = X.copy()
    for i in range(len(X_aug)):
        shift = int(rng.integers(-3, 4))
        X_aug[i] = np.roll(X_aug[i], shift=shift, axis=-1)
        alpha = float(rng.uniform(0.2, 0.5))
        noise = rng.normal(0.0, 0.08, size=X_aug[i].shape).astype(np.float32)
        X_aug[i] = X_aug[i] + alpha * profil_kipas[0] + noise
    X_list.append(X_aug)
    y_list.append(y)
    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)


def lapor_sprint2(nim: str, jalur: str, seed: int, model, Xva, yva, pred_val, kipas_va, durasi: float,
                  geser: int, laju: str, augmentasi: str):
    import json as _json
    from src.common import evaluate as _ev
    acc = _ev.akurasi(yva, pred_val)
    f1 = _ev.macro_f1(yva, pred_val)
    mt = data.metrik_tim(yva, pred_val, geser_isyarat=geser, kontinu=(laju == "efektif"))
    m0 = (kipas_va == 0)
    m255 = (kipas_va == 255)
    acc_k0 = float((pred_val[m0] == yva[m0]).mean()) if np.any(m0) else float("nan")
    acc_k255 = float((pred_val[m255] == yva[m255]).mean()) if np.any(m255) else float("nan")
    n_param = int(sum(p.numel() for p in model.parameters()))
    # Ukur latensi CPU 1 sampel (ms)
    model.eval()
    x1 = Xva[:1]
    with torch.no_grad():
        for _ in range(3):
            _ = model(x1)
        t_lat = time.perf_counter()
        n_rep = 20
        for _ in range(n_rep):
            _ = model(x1)
        lat_ms = (time.perf_counter() - t_lat) * 1000.0 / n_rep

    tambahan = {
        "jalur": jalur,
        "seed": seed,
        "geser": geser,
        "laju": laju,
        "augmentasi": augmentasi,
        "parameter": n_param,
        "latensi_ms": round(lat_ms, 3),
        "val_acc_kipas_0": round(acc_k0, 4),
        "val_acc_kipas_255": round(acc_k255, 4),
        **mt,
    }
    out_dir = AKAR / "results" / nim
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tambahan.json").write_text(_json.dumps(tambahan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SPRINT2] {nim} ({jalur}) seed={seed} | geser={geser} laju={laju} aug={augmentasi} | "
          f"acc={acc:.4f} f1={f1:.4f} per_penutur={mt['val_akurasi_per_penutur']:.4f} | "
          f"kipas0={acc_k0:.4f} kipas255={acc_k255:.4f} | param={n_param} lat={lat_ms:.2f}ms")


def ke_tensor_4d(X: np.ndarray) -> torch.Tensor:
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    return torch.from_numpy(arr)


class AudioCNN(nn.Module):
    def __init__(self, n_kelas: int = 10, dropout: float = 0.3, pooling: str = "rata"):
        super().__init__()
        self.pooling = pooling
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1)) if pooling == "rata" else nn.AdaptiveMaxPool2d((2, 2))
        in_fc = 64 if pooling == "rata" else 64 * 4
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_fc, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_kelas),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)
        return self.classifier(x)


def latih_dan_prediksi(seed: int, final: bool = False, geser: int = 2, laju: str = "efektif",
                       augmentasi: str = "tidak", pooling: str = "rata", epochs: int = 25):
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr, ytr, Xva, yva, Xte, kipas_tr, kipas_va = muat_data_sprint2(geser, laju)
    if augmentasi == "kipas_geser":
        Xtr, ytr = augmentasi_kipas_geser(Xtr, ytr, kipas_tr, seed)

    X_train = ke_tensor_4d(Xtr)
    y_train = torch.tensor(np.asarray(ytr, dtype=np.int64))
    X_val = ke_tensor_4d(Xva)

    model = AudioCNN(n_kelas=10, dropout=0.3, pooling=pooling)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    kriteria = nn.CrossEntropyLoss()

    batch_size = 32
    model.train()
    n = len(X_train)
    for _ in range(epochs):
        indices = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = indices[i:i + batch_size]
            optimizer.zero_grad()
            loss = kriteria(model(X_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        pred_val = model(X_val).argmax(dim=1).cpu().numpy()
        pred_test = model(ke_tensor_4d(Xte)).argmax(dim=1).cpu().numpy() if (final and Xte is not None) else None

    return model, X_val, yva, pred_val, pred_test, kipas_va


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="HANYA sprint terakhir")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--geser", type=int, default=2, choices=[0, 2])
    ap.add_argument("--laju", default="efektif", choices=["efektif", "header"])
    ap.add_argument("--augmentasi", default="tidak", choices=["tidak", "kipas_geser"])
    ap.add_argument("--pooling", default="cepat", choices=["rata", "cepat"])
    ap.add_argument("--epochs", type=int, default=25)
    a = ap.parse_args()

    t0 = time.time()
    model, X_val, yva, pred_val, pred_test, kipas_va = latih_dan_prediksi(
        a.seed, a.final, a.geser, a.laju, a.augmentasi, a.pooling, a.epochs
    )
    durasi = time.time() - t0
    lapor_sprint2(NIM, JALUR, a.seed, model, X_val, yva, pred_val, kipas_va, durasi, a.geser, a.laju, a.augmentasi)

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    env = os.environ.copy(); env["PYTHONUTF8"] = "1"
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)


if __name__ == "__main__":
    main()
