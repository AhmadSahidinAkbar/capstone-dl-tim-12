"""Pemuat data tim 12: perintah suara pengendali meja (10 kata) dari rekaman web.

Kontrak starter: ``TUGAS`` dan ``muat() -> X_train, y_train, X_val, y_val, X_test, y_test``.

Keputusan protokol (rinciannya di PROTOKOL.md):
- Audio = rekaman web peramban di laptop tim (``WEB``; jam sudah disamakan dengan komputer meja), label = ``label.csv``
  sesi meja (``SESI``). Dibaca sebagai satu aliran bersambung dengan laju sampel efektif (``sesi.Audio(kontinu=True)``):
  jam sampel mikrofon laptop tidak tepat 48 kHz.
- Contoh = **peristiwa ucapan** (``src.protokol.peristiwa``), dipotong 1 s di sekitar pusatnya, diberi kata kondisi
  tempatnya jatuh digeser ``GESER_ISYARAT`` kondisi. Besar geseran diuji dari isi ucapan (``python -m
  src.protokol.mutu``). Peristiwa yang jatuh di luar sesi dikeluarkan.
- Label = kata (10 kelas). Kipas (0/255) = bising pengganggu, bukan label.
- Satuan pemisahan = **partisipan** (satu blok per partisipan): uji 2, validasi 1, sisanya latih (``split.indeks``).
- X = log-mel 64 pita [N, 1, 64, 98] dinormalisasi per pita dari data latih.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict

import numpy as np

from src.common import manifest, split
from src.protokol import fitur, peristiwa, pisah, sesi

TUGAS = "klasifikasi"
KOLOM = "kata"
KELAS = ["nyalakan", "matikan", "kipas", "lampu", "pompa", "naik", "turun", "berhenti", "ya", "batal"]
METRIK_TIM = ("val_akurasi_per_penutur", "Akurasi per penutur")

SESI = "sesi-20261116-175655"
WEB = "web-20261116-175659-113b"
GESER_ISYARAT = 2
PORSI_UJI = 1 / 3
VERSI_FITUR = "t12-peristiwa-v2-kontinu"

FOLDER = manifest.AKAR / "data" / SESI
CACHE = manifest.AKAR / "data" / "cache"


def label_blok() -> tuple[list[dict], dict[str, list[dict]]]:
    label = sorted(sesi.baca_label(FOLDER), key=lambda b: int(b["no"]))
    blok = defaultdict(list)
    for b in label:
        blok[b["partisipan"]].append(b)
    return label, dict(blok)


def _sidik(geser_isyarat: int = GESER_ISYARAT, kontinu: bool = True) -> str:
    h = hashlib.sha256(VERSI_FITUR.encode())
    h.update((FOLDER / "label.csv").read_bytes())
    h.update((manifest.AKAR / "data" / WEB / "audio_index.csv").read_bytes())
    h.update(json.dumps([geser_isyarat, kontinu, peristiwa.AMBANG_DB, peristiwa.CELAH_S, peristiwa.MIN_S]).encode())
    return h.hexdigest()[:16]


def contoh(geser_isyarat: int = GESER_ISYARAT, kontinu: bool = True) -> dict:
    """Peristiwa ucapan berlabel (belum dinormalisasi), di-cache. Kunci: L [N, 64, 98], y, partisipan, kondisi,
    kipas, info (json)."""
    for s_ in (SESI, WEB):
        if not (manifest.AKAR / "data" / s_).exists():
            raise FileNotFoundError(f"data/{s_}/ belum ada (lihat data/MANIFEST.json).")
    berkas = CACHE / f"{_sidik(geser_isyarat=geser_isyarat, kontinu=kontinu)}.npz"
    if berkas.exists():
        with np.load(berkas) as z:
            return {k: (z[k].astype(np.float32) if k == "L" else z[k]) for k in z.files}
    label, blok = label_blok()
    au = sesi.Audio(manifest.AKAR / "data" / WEB, kontinu=kontinu)
    kol = {k: [] for k in ("L", "y", "partisipan", "kondisi", "kipas")}
    ev = peristiwa.kumpulkan(au, label, blok)
    luar = 0
    for e in ev:
        i = e["j"] - geser_isyarat
        if i < 0 or i >= len(label) or label[i]["partisipan"] != e["blok"]:
            luar += 1
            continue
        w = au.potong(e["pusat"] - 0.5, e["pusat"] + 0.5)
        if w is None:
            luar += 1
            continue
        kol["L"].append(fitur.logmel(w)); kol["y"].append(KELAS.index(label[i][KOLOM]))
        kol["partisipan"].append(e["blok"]); kol["kondisi"].append(int(label[i]["no"]))
        kol["kipas"].append(int(float(label[e["j"]]["kipas"])))
    hasil = {k: np.asarray(v, np.float32 if k == "L" else None) for k, v in kol.items()}
    hasil["info"] = np.array(json.dumps({"peristiwa": len(ev), "dikeluarkan": luar}))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(berkas, **{k: (v.astype(np.float16) if k == "L" else v) for k, v in hasil.items()})
    hasil["L"] = hasil["L"].astype(np.float16).astype(np.float32)
    return hasil


def bagian(geser_isyarat: int = GESER_ISYARAT, kontinu: bool = True) -> dict:
    c = contoh(geser_isyarat=geser_isyarat, kontinu=kontinu)
    orang = sorted(set(c["partisipan"].tolist()))
    sisa_idx, uji_idx = split.indeks(len(orang), porsi_val=PORSI_UJI)
    uji = sorted(orang[int(i)] for i in uji_idx)
    sisa = sorted(orang[int(i)] for i in sisa_idx)
    _, val_idx = split.indeks(len(sisa), porsi_val=1 / len(sisa))
    val = sorted(sisa[int(i)] for i in val_idx)
    lat = sorted(set(sisa) - set(val))
    return {"c": c, "partisipan": {"latih": lat, "val": val, "uji": uji},
            **{k: pisah.topeng(c["partisipan"], v) for k, v in (("latih", lat), ("val", val), ("uji", uji))}}


def metrik_tim(y: np.ndarray, p: np.ndarray, logit: np.ndarray | None = None,
               geser_isyarat: int = GESER_ISYARAT, kontinu: bool = True) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    p = p.argmax(1) if p.ndim == 2 else p.astype(int)
    b = bagian(geser_isyarat=geser_isyarat, kontinu=kontinu); c = b["c"]
    bag = "val" if int(b["val"].sum()) == len(y) else "uji"
    orang = c["partisipan"][b[bag]]
    per = {o: round(float((p[orang == o] == y[orang == o]).mean()), 4) for o in sorted(set(orang.tolist()))}
    return {"val_akurasi_per_penutur": round(float(np.mean(list(per.values()))), 4), "val_akurasi_penutur": per}


def muat(standar: bool = True, geser_isyarat: int = GESER_ISYARAT, kontinu: bool = True):
    """X [N, 1, 64, 98] float32 (dinormalisasi per pita dari data latih bila ``standar``), y int64."""
    b = bagian(geser_isyarat=geser_isyarat, kontinu=kontinu); c = b["c"]
    pisah.periksa_tidak_bocor(c["partisipan"][b["latih"]], c["partisipan"][b["val"]], c["partisipan"][b["uji"]])
    L, y = c["L"], c["y"].astype(np.int64)
    if standar:
        L = fitur.Standar(L[b["latih"]])(L)
    X = L[:, None]
    return (X[b["latih"]], y[b["latih"]], X[b["val"]], y[b["val"]], X[b["uji"]], y[b["uji"]])
