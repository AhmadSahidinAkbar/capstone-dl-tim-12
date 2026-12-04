"""Pemeriksaan mutu data (label sesi meja + audio rekaman web) → reports/mutu-data.md + reports/mutu.json

    python -m src.protokol.mutu

Kelengkapan kondisi per partisipan, cakupan rekaman web, jumlah peristiwa ucapan per partisipan dibanding jumlah
kondisi, uji geser label isyarat dari isi ucapan (1-NN DTW di dalam penutur), dan lantai bising rekaman web.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from src.common import manifest
from src.protokol import data, peristiwa, sesi


def main() -> None:
    label, blok = data.label_blok()
    log = (data.FOLDER / "log.txt").read_text(encoding="utf-8").strip().splitlines()
    web = manifest.AKAR / "data" / data.WEB
    au = sesi.Audio(web, kontinu=True)
    rekam = json.loads((web / "rekam-web.json").read_text("utf-8"))
    ev = peristiwa.kumpulkan(au, label, blok)
    per_ev = Counter(e["blok"] for e in ev)
    lantai = []
    for k, bs in blok.items():
        pot = [q for q in au.potongan if q.t1 > bs[0]["t_mulai_host"] and q.t0 < bs[-1]["t_selesai_host"]]
        x = au.potong(max(bs[0]["t_mulai_host"], pot[0].t0 + 0.01), pot[0].t1 - 0.01) if pot else None
        if x is not None:
            xf = peristiwa._bandpass(x); n = 160
            lantai.append(float(np.percentile(10 * np.log10((xf[: len(xf) // n * n].reshape(-1, n) ** 2).mean(1) + 1e-12), 20)))
    geser = peristiwa.uji_geser(au, ev, label, data.KOLOM)
    c = data.contoh()
    h = {"n_kondisi": len(label), "per_partisipan": {k: len(v) for k, v in sorted(blok.items())},
         "peristiwa_per_partisipan": dict(sorted(per_ev.items())), "peristiwa": len(ev),
         "contoh": int(len(c["y"])), "info": json.loads(str(c["info"])),
         "per_kelas": {data.KELAS[k]: int(v) for k, v in sorted(Counter(c["y"].tolist()).items())},
         "uji_geser": geser, "geser_terbaik": max(geser, key=geser.get), "lantai_dbfs": round(float(np.median(lantai)), 1),
         "mik": rekam["perangkat"]["mik"], "jam_ketelitian_ms": round(rekam["jam"]["ketelitianMs"]),
         "wifi_putus": sum("Wi-Fi ke ESP32 putus" in r for r in log),
         "celah_tampak_s": round(float(sum(max(0.0, c) for c in sesi.Audio(web).celah())), 1),
         "laju_efektif": round(au.laju_efektif or 0, 1),
         "audio_mulai_s": round(au.potongan[0].t0 - label[0]["t_mulai_host"], 1),
         "audio_sisa_s": round(au.potongan[-1].t1 - label[-1]["t_selesai_host"], 1)}
    (manifest.AKAR / "reports").mkdir(exist_ok=True)
    (manifest.AKAR / "reports" / "mutu.json").write_text(json.dumps(h, indent=2, ensure_ascii=False) + "\n", "utf-8")
    acak = 1 / len(data.KELAS)
    temuan = [
        f"**Label isyarat paling cocok pada geser +{h['geser_terbaik']} kondisi** (pencocokan ucapan di dalam penutur: "
        + ", ".join(f"geser {k} → {v:.2f}" for k, v in geser.items()) + f"; acak {acak:.2f}). Protokol memakai geser "
        f"+{data.GESER_ISYARAT}.",
        "Peristiwa ucapan per partisipan dibanding kondisi: "
        + ", ".join(f"{k} {per_ev.get(k, 0)}/{len(v)}" for k, v in sorted(blok.items()))
        + f". {h['info']['dikeluarkan']} peristiwa dikeluarkan (label jatuh di luar blok partisipan).",
        f"Rekaman web lewat peramban ({h['mik']}): lantai bising pita ucapan ±{h['lantai_dbfs']} dBFS (peredam bising "
        f"peramban). Jam disamakan dengan komputer meja (±{h['jam_ketelitian_ms']} ms); rekaman mulai "
        f"{abs(h['audio_mulai_s'])} s sebelum kondisi pertama, berakhir {h['audio_sisa_s']} s setelah kondisi terakhir.",
        f"Laju sampel efektif rekaman web {h['laju_efektif']:.0f} Hz (berkas menulis 48000). Bila dipetakan dengan 48000, waktu "
        f"tampak 'bercelah' total {h['celah_tampak_s']} s di antara potongan 60 s, padahal gelombangnya bersambung. Audio "
        "dibaca sebagai satu aliran dengan laju efektif (`sesi.Audio(kontinu=True)`).",
        f"Wi-Fi ESP32 putus {h['wifi_putus']} kali (audio web tidak terdampak).",
    ]
    baris = [
        "# Mutu data (label sesi meja + audio rekaman web)", "", "Dibangkitkan `python -m src.protokol.mutu`.", "",
        "## Kelengkapan", "", "| Pemeriksaan | Hasil |", "|---|---|",
        f"| Jumlah kondisi | {h['n_kondisi']} |",
        f"| Kondisi per partisipan | {', '.join(f'{k} {v}' for k, v in h['per_partisipan'].items())} |",
        f"| Peristiwa ucapan / contoh berlabel | {h['peristiwa']} / {h['contoh']} |",
        f"| Contoh per kelas | {', '.join(f'{k} {v}' for k, v in h['per_kelas'].items())} |",
        "", "## Uji geser label isyarat (1-NN DTW di dalam penutur)", "",
        "| Geser | " + " | ".join(str(k) for k in geser) + " |", "|---|" + "---|" * len(geser),
        "| Ketepatan | " + " | ".join(f"{v:.2f}" for v in geser.values()) + " |",
        "", "## Temuan", "", *(f"- {t}" for t in temuan), "",
    ]
    (manifest.AKAR / "reports" / "mutu-data.md").write_text("\n".join(baris), encoding="utf-8")
    print(json.dumps(h, ensure_ascii=False)[:500])


if __name__ == "__main__":
    main()
