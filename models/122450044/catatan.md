# Catatan Eksperimen Sprint 2 — Ahmad (122450044)
**Kartu:** #23 & #32 | **Jalur:** `cnn`

## 1. Tabel Ablation (1 Seed: `seed=1`)

| Varian | Deskripsi | `val_acc` | `val_macro_f1` | `val_akurasi_per_penutur` | Kipas 0 | Kipas 255 |
|---|---|---:|---:|---:|---:|---:|
| A0 | Tanpa geser (`--geser 0`, `pooling=rata`) | 0.1143 | 0.0357 | 0.1143 | 0.1429 | 0.0714 |
| A1 / N0 | Geser +2, tanpa augmentasi (`--geser 2 --pooling rata`) | 0.2647 | 0.1496 | 0.2647 | 0.2500 | 0.2857 |
| N1 | Geser +2, augmentasi kipas/geser (`--augmentasi kipas_geser --pooling rata`) | 0.2059 | 0.1423 | 0.2059 | 0.1500 | 0.2857 |
| Pooling cepat | Geser +2, `AdaptiveMaxPool2d(2,2)` (`--pooling cepat --augmentasi tidak`) | **0.4412** | **0.3367** | **0.4412** | **0.4000** | **0.5000** |

**Kesimpulan 1 kalimat:** Koreksi label `+2` (`A1`) menaikkan akurasi CNN dari acak (`0.1143` pada `A0`) menjadi `0.2647`, dan penggunaan `AdaptiveMaxPool2d(2,2)` (`--pooling cepat`) tanpa augmentasi memberikan hasil terbaik pada `seed=1` (`0.4412`), meski pada data latih kecil (110 sampel) variansi antar-seed tetap tinggi.

## 2. Konfigurasi Akhir (3 Seed: `seed=1, 2, 3`)
- **Konfigurasi terpilih:** `geser=2, laju=efektif, augmentasi=tidak, pooling=cepat` (`40.618` parameter, latensi CPU `1.92–3.54 ms`)
- **`data_hash`:** `48313c67f251833a4a64482f77e6cd34` (sama dengan `MANIFEST.json`)

| Seed | `val_acc` | `val_macro_f1` | `val_akurasi_per_penutur` | Kipas 0 | Kipas 255 | Durasi (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.4412 | 0.3367 | 0.4412 | 0.4000 | 0.5000 | ~10.5 |
| 2 | 0.1765 | 0.1111 | 0.1765 | 0.1000 | 0.2857 | ~10.5 |
| 3 | 0.2353 | 0.1641 | 0.2353 | 0.1500 | 0.3571 | 10.3 |
| **Rerata ± sb** | **0.2843 ± 0.1390** | **0.2040 ± 0.1180** | **0.2843 ± 0.1390** | **0.2167 ± 0.1607** | **0.3809 ± 0.1091** | **~10.4** |
