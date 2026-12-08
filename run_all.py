"""Satu perintah reproduksi tim.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...]

Menjalankan baseline dosen dan ``models/<nim>/run.py`` setiap anggota untuk tiap seed, lalu
merakit ``reports/hasil_komparasi.md`` dari ``results/*/metrics.json`` (hanya seed terakhir
yang tersimpan di metrics.json; sebaran antar-seed dicatat dari keluaran tiap run).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    a = ap.parse_args()

    if not a.tanpa_baseline:
        jalankan([sys.executable, "-m", "src.common.baseline", "--seed", str(a.seeds[0])])
    anggota = sorted(p for p in (AKAR / "models").iterdir() if p.is_dir() and (p / "run.py").exists()
                     and p.name != "TEMPLATE" and (a.hanya is None or p.name in a.hanya))
    ringkas: dict[str, list[dict]] = {}
    for m in anggota:
        for s in a.seeds:
            perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
            if a.final and s == a.seeds[-1]:
                perintah.append("--final")
            jalankan(perintah)
            res_dir = AKAR / "results" / m.name
            hasil_path = res_dir / "metrics.json"
            alt_path = res_dir / f"metrics_sesudah_tidak_seed{s}.json"
            hasil = json.loads(hasil_path.read_text("utf-8"))
            if hasil.get("seed") != s and alt_path.exists():
                hasil = json.loads(alt_path.read_text("utf-8"))
            ringkas.setdefault(m.name, []).append(hasil)

    non_dl_runs: list[dict] = []
    if not a.tanpa_baseline and (AKAR / "src" / "common" / "baseline_non_dl.py").exists():
        for s in a.seeds:
            jalankan([sys.executable, str(AKAR / "src" / "common" / "baseline_non_dl.py"), "--seed", str(s)])
            non_dl_path = AKAR / "results" / "baseline_non_dl" / "metrics.json"
            if non_dl_path.exists():
                non_dl_runs.append(json.loads(non_dl_path.read_text("utf-8")))

    baris = ["| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |", "|---|---|---|---|---|---|---|---|"]
    bl = AKAR / "results" / "baseline" / "metrics.json"
    if bl.exists():
        h = json.loads(bl.read_text("utf-8")); mt = h["metrik"]
        baris.append(f"| baseline | mlp dosen | {h['seed']} | {mt['val_acc']:.4f} | {mt['val_macro_f1']:.4f} | — | {h.get('durasi_detik', 0):.0f} | {h.get('perangkat', '')} |")
    for h in non_dl_runs:
        mt = h["metrik"]
        baris.append(f"| baseline_non_dl | {h.get('model', 'non_dl')} | {h['seed']} | {mt['val_acc']:.4f} | {mt['val_macro_f1']:.4f} | — | {h.get('durasi_detik', 0):.0f} | {h.get('perangkat', '')} |")
    for nim, daftar in ringkas.items():
        for h in daftar:
            mt = h["metrik"]
            baris.append(f"| {nim} | {h.get('model', '')} | {h['seed']} | {mt['val_acc']:.4f} | {mt['val_macro_f1']:.4f} | "
                         f"{mt.get('test_acc', float('nan')):.4f} | {h.get('durasi_detik', 0):.0f} | {h.get('perangkat', '')} |")

    def _rerata_sb(vals: list[float]) -> str:
        n = len(vals)
        mean = sum(vals) / n
        if n <= 1:
            return f"{mean:.4f} ± 0.0000"
        var = sum((x - mean) ** 2 for x in vals) / (n - 1)
        return f"{mean:.4f} ± {var ** 0.5:.4f}"

    ringkasan_baris = [
        "",
        "## Ringkasan Rerata ± Simpangan Baku",
        "",
        "| NIM | Model | n_seed | val_acc (rerata ± sb) | val_macro_f1 (rerata ± sb) |",
        "|---|---|---:|---|---|",
    ]
    if bl.exists():
        h = json.loads(bl.read_text("utf-8")); mt = h["metrik"]
        ringkasan_baris.append(f"| baseline | mlp dosen | 1 | {mt['val_acc']:.4f} ± 0.0000 | {mt['val_macro_f1']:.4f} ± 0.0000 |")
    if non_dl_runs:
        ringkasan_baris.append(
            f"| baseline_non_dl | {non_dl_runs[-1].get('model', 'non_dl')} | {len(non_dl_runs)} | "
            f"{_rerata_sb([x['metrik']['val_acc'] for x in non_dl_runs])} | "
            f"{_rerata_sb([x['metrik']['val_macro_f1'] for x in non_dl_runs])} |"
        )
    for nim, daftar in ringkas.items():
        ringkasan_baris.append(
            f"| {nim} | {daftar[-1].get('model', '')} | {len(daftar)} | "
            f"{_rerata_sb([x['metrik']['val_acc'] for x in daftar])} | "
            f"{_rerata_sb([x['metrik']['val_macro_f1'] for x in daftar])} |"
        )

    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.write_text("# Hasil komparasi (dibangkitkan run_all.py)\n\n" + "\n".join(baris + ringkasan_baris) + "\n", encoding="utf-8")
    print("tabel komparasi ->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
