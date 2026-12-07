"""Jalur Transformer — Nadya (123450083) | Sprint 2 #26 (Alternatif B-min)."""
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
import torch.nn.functional as F

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = "123450083"
JALUR = "trf"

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


def ke_tensor_trf(X: np.ndarray) -> torch.Tensor:
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    return torch.from_numpy(arr)


class AudioTransformerClassifier(nn.Module):
    def __init__(self, embed_dim: int = 64, num_heads: int = 4, num_layers: int = 2, num_classes: int = 10):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, embed_dim, kernel_size=(8, 4), stride=(8, 4))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=128, dropout=0.2, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(embed_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.patch_embed(x).flatten(2).transpose(1, 2)
        b = p.shape[0]
        tokens = torch.cat([self.cls_token.expand(b, -1, -1), p], dim=1)
        out = self.transformer(tokens)
        return self.fc(out[:, 0])


def latih_dan_prediksi(seed: int, final: bool = False, geser: int = 2, laju: str = "efektif",
                       augmentasi: str = "tidak", epochs: int = 25):
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr, ytr, Xva, yva, Xte, kipas_tr, kipas_va = muat_data_sprint2(geser, laju)
    if augmentasi == "kipas_geser":
        Xtr, ytr = augmentasi_kipas_geser(Xtr, ytr, kipas_tr, seed)

    X_train = ke_tensor_trf(Xtr)
    y_train = torch.tensor(np.asarray(ytr, dtype=np.int64))
    X_val = ke_tensor_trf(Xva)

    model = AudioTransformerClassifier(embed_dim=64, num_heads=4, num_layers=2, num_classes=10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)

    model.train()
    batch_size = 32
    n = len(X_train)
    for _ in range(epochs):
        perm = np.random.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            loss = F.cross_entropy(model(X_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        pred_val = model(X_val).argmax(1).cpu().numpy()
        pred_test = model(ke_tensor_trf(Xte)).argmax(1).cpu().numpy() if (final and Xte is not None) else None
    return model, X_val, yva, pred_val, pred_test, kipas_va


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--geser", type=int, default=2, choices=[0, 2])
    ap.add_argument("--laju", default="efektif", choices=["efektif", "header"])
    ap.add_argument("--augmentasi", default="tidak", choices=["tidak", "kipas_geser"])
    ap.add_argument("--epochs", type=int, default=25)
    a = ap.parse_args()

    t0 = time.time()
    model, X_val, yva, pred_val, pred_test, kipas_va = latih_dan_prediksi(
        a.seed, a.final, a.geser, a.laju, a.augmentasi, a.epochs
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
