# Catatan Eksperimen Sprint 2 — Nadya (123450083)
**Kartu:** #26 & #28 | **Jalur:** `trf` & `non_dl`

> **Catatan Pembimbing:** Pastikan R1 (`--laju efektif`) aktif; kerjakan juga ablation Non-DL (`baseline_non_dl.py --fitur logmel|mfcc --bobot none|balanced`).

## 1. Tabel Ablation Transformer (1 Seed: `seed=1`)
> Catatan: Isi angka dari keluaran terminal `[SPRINT2]` setelah menjalankan masing-masing varian.

| Varian | Deskripsi | `val_acc` | `val_macro_f1` | `val_akurasi_per_penutur` | Kipas 0 | Kipas 255 |
|---|---|---:|---:|---:|---:|---:|
| A0 | Tanpa geser (`--geser 0`) | 0.0857 | 0.1186 | 0.0857 | 0.0952 | 0.0714 |
| A1 | Geser +2 (`--geser 2`, standar) | 0.3235 | 0.2061 | 0.3235 | 0.3000 | 0.3571 |
| N0 | Tanpa augmentasi (`--augmentasi tidak`) | 0.3235 | 0.2061 | 0.3235 | 0.3000 | 0.3571 |
| N1 | Augmentasi kipas/geser (`--augmentasi kipas_geser`) | 0.2353 | 0.1580 | 0.2353 | 0.2000 | 0.2857 |
| R0 | Laju header 48 kHz (`--laju header`) *(opsional)* | 0.0588 | 0.0450 | 0.0588 | 0.1250 | 0.0000 |
| R1 | Laju efektif ~47,2 kHz (`--laju efektif`) *(opsional)* | 0.3235 | 0.2061 | 0.3235 | 0.3000 | 0.3571 |

**Kesimpulan 1 kalimat:** Koreksi pergeseran label `+2` (A1) dan penggunaan laju sampel efektif `~47,2 kHz` (R1) terbukti krusial untuk menaikkan akurasi Transformer dari tingkat acak (`0,0588`–`0,0857`) menjadi `0,3235`, sedangkan penambahan augmentasi `kipas_geser` (N1) justru menurunkan akurasi validasi ke `0,2353` sehingga konfigurasi tanpa augmentasi dipilih.

## 2. Konfigurasi Akhir Transformer (3 Seed: `seed=1, 2, 3`)
- **Konfigurasi terpilih:** `geser=2, laju=efektif, augmentasi=tidak`
- **`data_hash`:** `48313c67f251833a4a64482f77e6cd34` (wajib sama dengan `MANIFEST.json`)

| Seed | `val_acc` | `val_macro_f1` | `val_akurasi_per_penutur` | Kipas 0 | Kipas 255 | Latensi (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.3235 | 0.2061 | 0.3235 | 0.3000 | 0.3571 | 11.21 |
| 2 | 0.2941 | 0.1965 | 0.2941 | 0.3500 | 0.2143 | 1.88 |
| 3 | 0.2353 | 0.1819 | 0.2353 | 0.2000 | 0.2857 | 1.67 |
| **Rerata ± sb** | **0.2843 ± 0.0449** | **0.1948 ± 0.0122** | **0.2843 ± 0.0449** | **0.2833 ± 0.0764** | **0.2857 ± 0.0714** | **4.92 ± 5.45** |

## 3. Pembanding Non-DL — Kartu #28 (`src/common/baseline_non_dl.py`)

### 3.1 Ablation Fitur & Bobot Kelas (`seed=1`)

| Varian | Fitur | Bobot Kelas | `RF val_acc` | `SVM val_acc` | Terbaik (`val_acc`) | `val_macro_f1` |
|---|---|---|---:|---:|---:|---:|
| 1 | `logmel` | `none` | 0.3824 | 0.4118 | 0.4118 | 0.2818 |
| 2 | `mfcc` | `balanced` | 0.2647 | 0.3235 | 0.3235 | 0.2143 |
| 3 | `logmel` | `balanced` | 0.3235 | 0.4412 | **0.4412** | **0.3734** |
| 4 | `mfcc` | `none` | 0.3529 | 0.1765 | 0.3529 | 0.2533 |

**Kesimpulan 1 kalimat:** Kombinasi fitur `logmel` dengan pembobotan kelas `balanced` menghasilkan performa terbaik pada `SVM (RBF)` dengan `val_acc = 0,4412` dan `val_macro_f1 = 0,3734` (mengungguli `mfcc` dan `none`).

### 3.2 Konfigurasi Akhir Non-DL (3 Seed: `seed=1, 2, 3`, `fitur=logmel, bobot=balanced`)
- **`data_hash`:** `48313c67f251833a4a64482f77e6cd34`

| Seed | `RF val_acc` | `SVM val_acc` | Terbaik (`val_acc`) | `val_macro_f1` |
|---:|---:|---:|---:|---:|
| 1 | 0.3235 | 0.4412 | 0.4412 | 0.3734 |
| 2 | 0.4118 | 0.4412 | 0.4412 | 0.3734 |
| 3 | 0.3529 | 0.4412 | 0.4412 | 0.3734 |
| **Rerata ± sb** | **0.3627 ± 0.0450** | **0.4412 ± 0.0000** | **0.4412 ± 0.0000** | **0.3734 ± 0.0000** |
