# Capstone Deep Learning — Tim 12 (DL Lovers): Pengendali Meja Cerdas Berbasis Suara

Repositori Tim 12 untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model** (Program Studi Sains Data ITERA, Data Science Workbench).

- **Laporan Tim:** [reports/tim.md](reports/tim.md)
- **Catatan Penggunaan AI:** [AI_LOG.md](AI_LOG.md)
- **Tabel Komparasi Otomatis:** [reports/hasil_komparasi.md](reports/hasil_komparasi.md)
- **Protokol Evaluasi:** [src/protokol/PROTOKOL.md](src/protokol/PROTOKOL.md)

## Kasus & Pertanyaan yang Dijawab
- **Kasus:** Klasifikasi **10 kata perintah suara pengendali meja** (*nyalakan, matikan, kipas, lampu, pompa, naik, turun, berhenti, ya, batal*) pada kondisi **kipas mati (`0`)** dan **kipas menyala (`255`)**.
- **Pertanyaan yang dijawab:**
  1. Sejauh mana koreksi pergeseran label (`+2`) dan laju sampel efektif (`~47,2 kHz`) memulihkan keterpisahan sinyal ucapan terhadap label sesi?
  2. Keluarga model Deep Learning mana (CNN, Transfer Learning, RNN Bi-GRU, Transformer, Autoencoder) yang paling tahan terhadap bising kipas `255` dan paling layak dijalankan ringan di CPU sebagai purwarupa offline (**B-min**)?

## Data Meja & Protokol Evaluasi
- **Sumber sesi:** `web-20261116-175659-113b` (audio rekaman web kontinu pada laju efektif `~47.240 Hz`) dan `sesi-20261116-175655` (label kondisi & aktuator kipas). Daftar berkas dan `sha256` tercatat di [data/MANIFEST.json](data/MANIFEST.json).
- **Masukan & label:** Log-mel spektrogram **64 pita** (jendela 1 detik di sekitar pusat peristiwa ucapan, `[N, 1, 64, 98]`) dengan koreksi label kata kondisi ke-$(j-2)$ (`GESER_ISYARAT = 2`), normalisasi per pita dihitung dari data latih saja.
- **Pemisahan per penutur (anti-leakage):**
  - **Latih (`P03, P04, P05`):** 110 kata
  - **Validasi (`P06`):** 34 kata
  - **Uji (`P01, P02`):** 73 kata *(belum disentuh; hanya dievaluasi sekali pada sprint terakhir dengan `--final`)*
- **`data_hash`:** `48313c67f251833a4a64482f77e6cd34`
- **Anggaran & aturan:** ≤ 20 menit pelatihan di CPU laptop per jalur per seed; konfigurasi akhir dievaluasi pada 3 seed (`1, 2, 3`).

## Jalur yang Dibandingkan & Hasil Komparasi (3 Seed)

| NIM | Jalur | Model | `n_seed` | `val_acc` (rerata ± sb) | `val_macro_f1` (rerata ± sb) |
|---|---|---|---:|---|---|
| `baseline` | Starter | MLP NumPy | 1 | `0.1176 ± 0.0000` | `0.0211 ± 0.0000` |
| `baseline_non_dl` | Non-DL | RF / SVM (`logmel`) | 3 | `0.4118 ± 0.0000` | `0.2818 ± 0.0000` |
| `122450044` | `cnn` | AudioCNN 2D | 3 | `0.3137 ± 0.0612` | `0.2171 ± 0.0301` |
| `123450034` | `tl` | MobileNetV3 Small | 3 | `0.1961 ± 0.0899` | `0.1071 ± 0.0861` |
| `123450053` | `rnn` | Bi-GRU (`N1` `kipas_geser`) | 3 | `0.2745 ± 0.0899` | `0.2521 ± 0.1058` |
| `123450083` | `trf` | Audio Transformer | 3 | `0.2843 ± 0.0449` | `0.1948 ± 0.0122` |
| `123450094` | `ae` | Conv Autoencoder | 3 | `0.4706 ± 0.0000` | `0.3956 ± 0.0186` |

## Purwarupa B-min (Sprint 2 — Kartu #30)
- **Jalur terpilih:** **RNN Bi-GRU (`123450053`)** — dipilih dibanding Transformer (`123450083`) karena akurasi validasi lebih tinggi pada kandidat B-min (`0.2941` vs `0.2353`) dan berjalan ringan offline di CPU.
- **Artefak inferensi:** `purwarupa/bmin_model.pt` ([purwarupa/ekspor_bmin.py](purwarupa/ekspor_bmin.py))
- **Ukuran model:** **536.3 KB**
- **Latensi CPU total** (ekstraksi log-mel + inferensi 1 detik): **26.98 ms**

### Contoh Inferensi Validasi (5 Sampel)

| Indeks Val | Kipas | Label Asli | Prediksi B-min | Benar? |
|---:|---:|---|---|---|
| 0 | 255 | berhenti | ya | Tidak |
| 3 | 255 | matikan | kipas | Tidak |
| 4 | 255 | nyalakan | turun | Tidak |
| 1 | 0 | lampu | turun | Tidak |
| 2 | 0 | turun | lampu | Tidak |

## Batas Berlaku Data
- Jumlah contoh masih terbatas (110 latih, 34 validasi hanya pada 1 penutur `P06`), sehingga selisih 1 kata bernilai ~`0.029` akurasi.
- Deteksi peristiwa ucapan + geser `+2` belum sempurna: beberapa kondisi tidak memicu peristiwa atau menggabungkan dua ucapan berdekatan, sehingga sebagian kecil label latih berpotensi bergeser.
- Data uji (`P01, P02` = 73 kata) belum dievaluasi di Sprint 2.

## Anggota Tim 12
| Anggota | NIM | Jalur | Tugas Sampingan |
|---|---|---|---|
| Ahmad Sahidin Akbar | `122450044` | `cnn` | Koordinator Tim |
| Kharisma Mustika Sari | `123450034` | `tl` | Penjaga Data & Evaluasi |
| Khazanatil Ilmi | `123450053` | `rnn` | Integrator Sistem |
| Nadya Ratu Anjani | `123450083` | `trf` & `non_dl` | Analis Utama |
| Tanty Widiyastuti | `123450094` | `ae` | Reproduksi & Demo |

## Cara menjalankan ulang

```bash
cd <repo-tim-12>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Data (satu kali)
# sesi-20261116-175655 (label) + web-20261116-175659-113b (audio)
# ekstrak sesuai data/MANIFEST.json

python -m src.protokol.mutu            # uji geser + laju efektif -> reports/mutu-data.md
python -m pytest -q

# DoD A
python run_all.py --seeds 1 2 3

# Disarankan sebelum Laporan
python -m src.protokol.analisis
```

*(Pada Windows PowerShell, aktifkan virtual environment dengan `.venv\Scripts\Activate.ps1`.)*

Lisensi: MIT.
