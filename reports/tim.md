# Laporan tim — <Nama tim>

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan
Apa yang dibandingkan, pada kasus apa, dan satu kalimat temuan utama.

## Protokol
Apa yang membuat perbandingan antar-model adil: split beku (seed 2026), metrik, anggaran
komputasi, jumlah seed, cara data uji dievaluasi (sekali, oleh siapa, kapan).

## Hasil
Tabel komparasi lima model (+ baseline): val_acc dan val_macro_f1 rerata ± sb dari 3 seed,
jumlah parameter, durasi, test_acc (sekali). Satu analisis kesalahan per model (kelas yang
sering tertukar).

## Analisis
Mengapa hasilnya berbeda: penjelasan mekanistik yang diuji (bukan hanya "A lebih baik dari
B"); bedakan fakta eksperimen, interpretasi, dan dugaan.

## Rekomendasi
Model mana yang layak untuk anggaran komputasi ini, dengan alasan dari bukti dan batas
berlakunya.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|

Komponen yang tidak tersedia (bila ada): siapa, mengapa, dan dampaknya pada komparasi.


## Purwarupa B-min (Kartu #30)

- **Jalur Terpilih**: **RNN Bi-GRU (`123450053`)** (dipilih berdasarkan akurasi validasi `0.2941` vs Transformer `0.2353` serta ukuran dan latensi CPU yang ringan untuk inferensi offline).
- **Artefak**: `purwarupa/bmin_model.pt` (**536.3 KB**)
- **Latensi CPU total (log-mel + inferensi 1s)**: **26.98 ms**

| Indeks Val | Kipas | Label Asli | Prediksi B-min | Benar? |
|---:|---:|---|---|---|
| 0 | 255 | berhenti | ya | Tidak |
| 3 | 255 | matikan | kipas | Tidak |
| 4 | 255 | nyalakan | turun | Tidak |
| 1 | 0 | lampu | turun | Tidak |
| 2 | 0 | turun | lampu | Tidak |
