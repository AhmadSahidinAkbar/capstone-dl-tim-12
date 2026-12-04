# Catatan Eksperimen Sprint 2 — Khazanatil (123450053)
**Kartu:** #25 & #31 | **Jalur:** `rnn`

> **Catatan Pembimbing:** Fokus 3 seed, aktifkan augmentasi N1 (`--augmentasi kipas_geser`), pantau kipas 0 vs 255.

## 1. Tabel Ablation (1 Seed: `seed=1`)
> Catatan: Isi angka dari keluaran terminal `[SPRINT2]` setelah menjalankan masing-masing varian.

| Varian | Deskripsi | `val_acc` | `val_macro_f1` | `val_akurasi_per_penutur` | Kipas 0 | Kipas 255 |
|---|---|---:|---:|---:|---:|---:|
| A0 | Tanpa geser (`--geser 0 --augmentasi tidak`) | 0.1429 | 0.1171 | 0.1429 | 0.1429 | 0.1429 |
| A1 | Geser +2 (`--geser 2`, standar) | 0.2647 | 0.1831 | 0.2647 | 0.1500 | 0.4286 |
| N0 | Tanpa augmentasi (`--geser 2 --augmentasi tidak`) | 0.2647 | 0.1831 | 0.2647 | 0.1500 | 0.4286 |
| N1 | Augmentasi kipas/geser (`--geser 2 --augmentasi kipas_geser`) | 0.1765 | 0.1373 | 0.1765 | 0.1000 | 0.2857 |
| R0 | Laju header 48 kHz (`--laju header`) *(opsional)* | — | — | — | — | — |
| R1 | Laju efektif ~47,2 kHz (`--laju efektif`) *(opsional)* | 0.1765 | 0.1373 | 0.1765 | 0.1000 | 0.2857 |

**Kesimpulan 1 kalimat:** Koreksi label `+2` (`A1`) menaikkan `val_acc` Bi-GRU dari hampir acak (`0.1429` pada `A0`) menjadi `0.2647`, sedangkan pada `seed=1` augmentasi `N1` menurunkan skor tunggal tetapi pada evaluasi 3 seed menghasilkan rerata lebih tinggi (`0.2745 ± 0.0899`) dan lebih stabil di kondisi Kipas 255 (`0.3333 ± 0.0412` vs Kipas 0 `0.2333 ± 0.1258`).

## 2. Konfigurasi Akhir (3 Seed: `seed=1, 2, 3`)
- **Konfigurasi terpilih:** `geser=2, laju=efektif, augmentasi=kipas_geser` (133.322 parameter, latensi CPU 11.42–45.66 ms)
- **`data_hash`:** `48313c67f251833a4a64482f77e6cd34` (sama dengan `MANIFEST.json`)

| Seed | `val_acc` | `val_macro_f1` | `val_akurasi_per_penutur` | Kipas 0 | Kipas 255 | Durasi (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.1765 | 0.1373 | 0.1765 | 0.1000 | 0.2857 | 150.1 |
| 2 | 0.3529 | 0.3457 | 0.3529 | 0.3500 | 0.3571 | ~155 |
| 3 | 0.2941 | 0.2733 | 0.2941 | 0.2500 | 0.3571 | 119.8 |
| **Rerata ± sb** | **0.2745 ± 0.0899** | **0.2521 ± 0.1058** | **0.2745 ± 0.0899** | **0.2333 ± 0.1258** | **0.3333 ± 0.0412** | **~142** |
