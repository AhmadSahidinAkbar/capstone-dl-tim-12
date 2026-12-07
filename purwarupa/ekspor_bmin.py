"""Ekspor & Pengujian Purwarupa B-min — Tanty (123450094) | Sprint 2 #30.

Jalankan setelah jalur B-min (default: RNN 123450053) selesai dilatih:
    python purwarupa/ekspor_bmin.py --seed 1
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
from src.protokol import data, fitur  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jalur-nim", default="123450053", help="NIM kandidat B-min (default RNN: 123450053)")
    a = ap.parse_args()

    run_path = AKAR / "models" / a.jalur_nim / "run.py"
    spec = importlib.util.spec_from_file_location("bmin_run", run_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model, X_val, yva, pred_val, _, kipas_va = mod.latih_dan_prediksi(seed=a.seed)
    model.eval()

    out_dir = AKAR / "purwarupa"
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / "bmin_model.pt"
    ts_model = torch.jit.trace(model, X_val[:1])
    ts_model.save(str(pt_path))
    ukuran_kb = pt_path.stat().st_size / 1024.0

    # Ukur latensi ekstraksi log-mel + inferensi 1 jendela 1 detik (16000 sampel simulasi)
    dummy_audio = np.zeros(16000, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(10):
        lm = fitur.logmel(dummy_audio)
        x_in = torch.from_numpy(lm.T[None, :, :]).float() if a.jalur_nim == "123450053" else torch.from_numpy(lm[None, None, :, :]).float()
        with torch.no_grad():
            _ = ts_model(x_in)
    lat_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    print(f"Purwarupa B-min tersimpan: {pt_path.relative_to(AKAR)} ({ukuran_kb:.1f} KB)")
    print(f"Latensi CPU total (log-mel + inferensi 1s): {lat_ms:.2f} ms")

    # Cetak 5 contoh validasi (prioritas yang ada kipas 255)
    idx_255 = np.where(kipas_va == 255)[0][:3]
    idx_0 = np.where(kipas_va == 0)[0][:2]
    contoh_idx = np.concatenate([idx_255, idx_0])
    print("\n| Indeks Val | Kipas | Label Asli | Prediksi B-min | Benar? |")
    print("|---:|---:|---|---|---|")
    for idx in contoh_idx:
        asli = data.KELAS[int(yva[idx])]
        pred = data.KELAS[int(pred_val[idx])]
        ok = "Ya" if int(yva[idx]) == int(pred_val[idx]) else "Tidak"
        print(f"| {int(idx)} | {int(kipas_va[idx])} | {asli} | {pred} | {ok} |")


if __name__ == "__main__":
    main()
