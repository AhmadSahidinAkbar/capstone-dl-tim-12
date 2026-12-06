# Catatan Eksperimen Sprint 2 — Tanty (123450094)
**Kartu:** #27 & #30 | **Jalur:** `ae`

## 1. Tabel Ablation (1 Seed: `seed=1`)
> Catatan: Isi angka dari keluaran terminal `[SPRINT2]` setelah menjalankan masing-masing varian.

| Varian | Deskripsi | `val_acc` | `val_macro_f1` | `val_akurasi_per_penutur` | Kipas 0 | Kipas 255 |
|---|---|---:|---:|---:|---:|---:|
| A0 | Tanpa geser (`--geser 0`) | | | | | |
| A1 | Geser +2 (`--geser 2`, standar) | | | | | |
| N0 | Tanpa augmentasi (`--augmentasi tidak`) | | | | | |
| N1 | Augmentasi kipas/geser (`--augmentasi kipas_geser`) | | | | | |
| R0 | Laju header 48 kHz (`--laju header`) *(opsional)* | | | | | |
| R1 | Laju efektif ~47,2 kHz (`--laju efektif`) *(opsional)* | | | | | |

**Kesimpulan 1 kalimat:** *(tulis kesimpulan utama dari tabel ablation di atas)*

## 2. Konfigurasi Akhir (3 Seed: `seed=1, 2, 3`)
- **Konfigurasi terpilih:** *(mis. `geser=2, laju=efektif, augmentasi=kipas_geser`)*
- **`data_hash`:** `48313c67f251833a4a64482f77e6cd34` (wajib sama dengan `MANIFEST.json`)

| Seed | `val_acc` | `val_macro_f1` | `val_akurasi_per_penutur` | Kipas 0 | Kipas 255 | Durasi (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | | | | | | |
| 2 | | | | | | |
| 3 | | | | | | |
| **Rerata ± sb** | | | | | | |
