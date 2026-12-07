"""Pembanding Non-DL — Nadya (123450083) | Sprint 2 #28."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common import evaluate  # noqa: E402
from src.protokol import data, fitur  # noqa: E402


def ekstraksi_fitur(X: np.ndarray, jenis: str = "logmel") -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr.squeeze(1)  # [N, 64, 98]
    if jenis == "mfcc":
        arr = fitur.mfcc(arr, 20)
    return np.concatenate([arr.mean(axis=2), arr.std(axis=2)], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fitur", default="logmel", choices=["logmel", "mfcc"])
    ap.add_argument("--bobot", default="none", choices=["none", "balanced"])
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    t0 = time.time()
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    Xtr_f = ekstraksi_fitur(Xtr, a.fitur)
    Xva_f = ekstraksi_fitur(Xva, a.fitur)

    cw = None if a.bobot == "none" else "balanced"
    rf = RandomForestClassifier(n_estimators=200, random_state=a.seed, class_weight=cw, n_jobs=1).fit(Xtr_f, ytr)
    pred_rf = rf.predict(Xva_f)

    scaler = StandardScaler()
    svm = SVC(kernel="rbf", random_state=a.seed, class_weight=cw).fit(scaler.fit_transform(Xtr_f), ytr)
    pred_svm = svm.predict(scaler.transform(Xva_f))

    acc_rf = evaluate.akurasi(yva, pred_rf)
    acc_svm = evaluate.akurasi(yva, pred_svm)
    pred_best = pred_rf if acc_rf >= acc_svm else pred_svm
    durasi = time.time() - t0

    out = AKAR / "results" / "baseline_non_dl"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_best))
    print(f"[NON-DL] seed={a.seed} fitur={a.fitur} bobot={a.bobot} | RF={acc_rf:.4f} SVM={acc_svm:.4f}")

    cmd = [sys.executable, "-m", "src.common.evaluate", "--nim", "baseline_non_dl", "--model", "non_dl",
           "--seed", str(a.seed), "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}",
           "--perangkat", a.perangkat]
    env = os.environ.copy(); env["PYTHONUTF8"] = "1"
    subprocess.run(cmd, check=True, cwd=AKAR, env=env)


if __name__ == "__main__":
    main()
