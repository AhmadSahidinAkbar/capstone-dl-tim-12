"""Tes protokol tim 12: pendeteksi peristiwa, pemisahan per partisipan, label acak (data meja bila ada)."""
import numpy as np
import pytest

from src.protokol import data, peristiwa


def test_cari_peristiwa_menemukan_dua_ledakan():
    rng = np.random.default_rng(0)
    x = 1e-4 * rng.standard_normal(48000).astype(np.float32)
    t = np.arange(8000) / 16000
    x[8000:16000] += 0.3 * np.sin(2 * np.pi * 800 * t); x[32000:40000] += 0.3 * np.sin(2 * np.pi * 1200 * t)
    ev = peristiwa.cari(x, 100.0)
    assert len(ev) == 2 and abs(ev[0][0] - 100.5) < 0.1 and abs(ev[1][0] - 102.0) < 0.1


nyata = pytest.mark.skipif(not (data.FOLDER.exists() and (data.FOLDER.parent / data.WEB).exists()), reason="data belum ada")


@nyata
def test_partisipan_terpisah():
    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    p = data.bagian()["partisipan"]
    assert not set(p["uji"]) & set(p["latih"] + p["val"]) and not set(p["val"]) & set(p["latih"])
    assert Xtr.shape[1:3] == (1, 64) and len(np.unique(ytr)) == len(data.KELAS)


@nyata
def test_label_acak_setara_tebakan():
    from sklearn.ensemble import RandomForestClassifier
    from src.protokol import fitur

    b = data.bagian(); c = b["c"]
    M = fitur.mfcc(c["L"], 20); F = np.concatenate([M.mean(-1), M.std(-1)], 1)
    y = np.random.default_rng(0).permutation(c["y"][b["latih"]])
    m = RandomForestClassifier(200, random_state=0, n_jobs=1).fit(F[b["latih"]], y)
    acc = float((m.predict(F[b["val"]]) == c["y"][b["val"]]).mean())
    assert acc < 2.5 / len(data.KELAS), f"akurasi {acc:.2f} dengan label acak"
