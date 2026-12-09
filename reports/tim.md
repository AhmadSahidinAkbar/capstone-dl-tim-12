# Laporan Sprint 2 — Tim 12 (DL Lovers)

## Ringkasan

Tim membandingkan lima keluarga model dan dua pembanding untuk mengenali 10 perintah suara bahasa Indonesia pada meja cerdas, dengan kipas mati (PWM 0) dan menyala (PWM 255). Autoencoder mencatat akurasi dan macro-F1 tertinggi pada run integrasi. Bi-GRU didemonstrasikan sebagai purwarupa B-min pada kartu #30.

## Protokol

- Data primer: sesi meja sesi-20261116-175655 dan audio web web-20261116-175659-113b. Berkas tercatat di [manifest](../data/MANIFEST.json). Rekaman HP merupakan domain terpisah.
- Protokol L2 memakai koreksi label +2, laju efektif sekitar 47,2 kHz, jendela audio satu detik, dan log-mel 64 pita. Normalisasi memakai statistik data latih.
- Split per penutur: P03–P05 (110 contoh latih), P06 (34 contoh validasi, 20 pada kipas 0 dan 14 pada kipas 255). P01–P02 disimpan untuk evaluasi akhir. Sprint 2 dijalankan tanpa opsi `--final`.
- Hash protokol: `48313c67f251833a4a64482f77e6cd34`. Reproduksi: `python run_all.py --seeds 1 2 3` setelah data dan dependensi disiapkan sesuai [README](../README.md#cara-menjalankan-ulang).

## Hasil komparasi

Angka berasal dari [run integrasi](hasil_komparasi.md). Satu seed MLP belum cukup untuk mengukur variasi antar-seed.

| Model | Seed | Akurasi validasi | Macro-F1 validasi | Durasi per seed (s, dibulatkan) |
|---|---:|---:|---:|---|
| MLP dosen | 1 | 0,1176 | 0,0211 | 0 |
| Non-DL RF/SVM | 3 | 0,4118 ± 0,0000 | 0,2818 ± 0,0000 | 1 / 0 / 0 |
| CNN | 3 | 0,3137 ± 0,0612 | 0,2171 ± 0,0301 | 7 / 7 / 15 |
| Transfer Learning | 3 | 0,1961 ± 0,0899 | 0,1071 ± 0,0861 | 33 / 32 / 57 |
| RNN Bi-GRU | 3 | 0,2745 ± 0,0899 | 0,2521 ± 0,1058 | 120 / 55 / 83 |
| Transformer | 3 | 0,2843 ± 0,0449 | 0,1948 ± 0,0122 | 93 / 134 / 91 |
| Autoencoder | 3 | 0,4706 ± 0,0000 | 0,3956 ± 0,0186 | 34 / 34 / 9 |

### Ablation seed 1

A0/A1 membandingkan label tanpa/dengan koreksi +2. N0/N1 membandingkan konfigurasi tanpa/dengan augmentasi. Angka pada kolom kipas adalah N0 → N1.

| Jalur | Akurasi A0 → A1 | Akurasi N0 → N1 | Kipas 0 | Kipas 255 |
|---|---|---|---|---|
| [CNN](../models/122450044/catatan.md) | 0,1143 → 0,2647 | 0,2647 → 0,2059 | 0,2500 → 0,1500 | 0,2857 → 0,2857 |
| [Transfer Learning](../models/123450034/catatan.md) | 0,1143 → 0,2941 | 0,2941 → 0,2059 | — | — |
| [RNN](../models/123450053/catatan.md) | 0,1429 → 0,2647 | 0,2647 → 0,1765 | 0,1500 → 0,1000 | 0,4286 → 0,2857 |
| [Transformer](../models/123450083/catatan.md) | 0,0857 → 0,3235 | 0,3235 → 0,2353 | 0,3000 → 0,2000 | 0,3571 → 0,2857 |
| [Autoencoder, kartu #27](https://sd.itera.ac.id/workbench/capstone/tim/tim_fbbcbd7c715d) | 0,1429 → 0,4706 | 0,4706 → 0,4118 | 0,5000 → 0,4000 | 0,4286 → 0,4286 |

CNN dengan pooling cepat mencapai 0,4412 pada seed 1 di kartu #23. Transformer memakai laju efektif setelah akurasi berubah dari 0,0588 (header 48 kHz) menjadi 0,3235. Uji non-DL pada kartu #28 mencatat SVM log-mel dengan bobot seimbang 0,4412 ± 0,0000, sedangkan tabel integrasi mencatat 0,4118 ± 0,0000. Catatan CNN #23 mencatat 0,2843 ± 0,1390, sedangkan tabel integrasi mencatat 0,3137 ± 0,0612. Penyebab selisih CNN belum terverifikasi.

## Analisis dan batas data

- Akurasi A1 lebih tinggi dari A0 pada kelima jalur. Pada TL, validasi berubah dari 35 menjadi 34 contoh, sehingga hasil ablation bersifat indikatif.
- Augmentasi menurunkan akurasi seed 1 pada lima jalur. Pada hasil akhir RNN, akurasi tiga seed per kondisi adalah 0,2333 ± 0,1258 (kipas 0) dan 0,3333 ± 0,0412 (kipas 255). Transformer mencatat 0,2833 ± 0,0764 dan 0,2857 ± 0,0714.
- Contoh kesalahan B-min mencakup lampu → turun, turun → lampu, dan matikan → kipas. Kelima contoh yang tercantum di README salah. Gunakan tabel agregat untuk membaca kinerja validasi.
- Selisih satu prediksi benar dari 34 contoh setara 2,94 poin persentase. Split ini hanya menggambarkan P06. Generalisasi ke penutur dan kondisi lain belum terukur.

## Rekomendasi purwarupa

Bi-GRU (133.322 parameter) adalah model B-min yang didokumentasikan untuk inferensi offline. Kartu #30 mencatat artefak TorchScript 536,3 KB dan 26,98 ms untuk ekstraksi log-mel dan inferensi satu detik. Autoencoder mencatat skor validasi terbaik pada run integrasi. Pemilihan model untuk penerapan berikutnya memerlukan pengukuran ukuran dan latensi dengan metode yang sama untuk setiap kandidat. [Dokumentasi B-min di README](../README.md#purwarupa-b-min-sprint-2--kartu-30)

## Pembagian kerja

| Anggota | NIM | Kontribusi laporan |
|---|---|---|
| Ahmad Sahidin Akbar | 122450044 | CNN, rangkuman dan koordinasi #32 |
| Kharisma Mustika Sari | 123450034 | Transfer Learning dan protokol data #29 |
| Khazanatil Ilmi | 123450053 | RNN, tabel integrasi dan reproduksi #31 |
| Nadya Ratu Anjani | 123450083 | Transformer dan analisis non-DL |
| Tanty Widiyastuti | 123450094 | Autoencoder dan purwarupa B-min #30 |

[AI Log tim](../AI_LOG.md) · [Draf Portofolio](https://sd.itera.ac.id/portofolio/#/p/capstone-dl-tim-12)
