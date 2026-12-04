"""Analisis validasi → reports/kesalahan.md + reports/kesalahan.json

    python -m src.protokol.analisis

Per model: akurasi per penutur, akurasi per keadaan kipas, F1 per kelas, dan pasangan kelas yang paling sering
tertukar.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from src.common import manifest
from src.protokol import data

NAMA = {"baseline": "baseline starter", "contoh-cnn": "CNN", "contoh-tl": "TL", "contoh-rnn": "RNN",
        "contoh-trf": "Transformer", "contoh-ae": "AE", "non-dl": "non-DL"}


def main() -> None:
    akar = manifest.AKAR
    b = data.bagian(); c = b["c"]; m = b["val"]
    y = c["y"][m].astype(int); kipas = c["kipas"][m]
    hasil = {}
    for d in sorted((akar / "results").iterdir()):
        if not (d / "pred_val.npy").exists():
            continue
        p = np.load(d / "pred_val.npy"); p = p.argmax(1) if p.ndim == 2 else p.astype(int)
        f1 = {}
        for i, n in enumerate(data.KELAS):
            tp = int(((p == i) & (y == i)).sum()); fp = int(((p == i) & (y != i)).sum()); fn = int(((p != i) & (y == i)).sum())
            f1[n] = round(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn), 3)
        tukar = Counter((data.KELAS[a], data.KELAS[t]) for a, t in zip(y, p) if a != t).most_common(3)
        hasil[d.name] = {**data.metrik_tim(y, p), "akurasi": round(float((p == y).mean()), 3),
                         "per_kipas": {int(k): round(float((p[kipas == k] == y[kipas == k]).mean()), 3) for k in sorted(set(kipas.tolist()))},
                         "f1": f1, "tukar": [f"{a}→{t} ({n})" for (a, t), n in tukar]}
    kol = list(hasil)
    baris = ["# Analisis validasi (seed 1)", "", f"Validasi = partisipan {', '.join(b['partisipan']['val'])} ({len(y)} peristiwa).", "",
             "| Ukuran | " + " | ".join(NAMA.get(k, k) for k in kol) + " |", "|---|" + "---|" * len(kol),
             "| **Akurasi per penutur** | " + " | ".join(f"**{hasil[k]['val_akurasi_per_penutur']:.2f}**" for k in kol) + " |"]
    for kp in sorted({x for k in kol for x in hasil[k]["per_kipas"]}):
        baris.append(f"| akurasi · kipas {kp} | " + " | ".join(f"{hasil[k]['per_kipas'].get(kp, float('nan')):.2f}" for k in kol) + " |")
    for n in data.KELAS:
        baris.append(f"| F1 {n} | " + " | ".join(f"{hasil[k]['f1'][n]:.2f}" for k in kol) + " |")
    baris += ["", "Paling sering tertukar (benar→tebakan):", *[f"- {NAMA.get(k, k)}: {', '.join(hasil[k]['tukar'])}" for k in kol]]
    (akar / "reports" / "kesalahan.md").write_text("\n".join(baris) + "\n", encoding="utf-8")
    (akar / "reports" / "kesalahan.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"{len(kol)} kolom → reports/kesalahan.md")


if __name__ == "__main__":
    main()
