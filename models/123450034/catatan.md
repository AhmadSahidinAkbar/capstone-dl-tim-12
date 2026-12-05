# Catatan Model 123450034 — Kharisma Mustika Sari

**Jalur Model:** Transfer Learning / Fine-Tuning (Modul 06)  
**Kasus:** Klasifikasi 10 Perintah Suara Pengendali Meja  
**Arsitektur:** MobileNetV3 Small pretrained ImageNet  
**Input:** Log-mel 64 pita, fitur kontinu 98 frame  
**Status:** Eksperimen Sprint 2 — Kartu #24

## 1. Arsitektur Model

Model menggunakan MobileNetV3 Small dengan bobot pralatih ImageNet dari `torchvision`.

- Input spektrogram satu kanal direplikasi menjadi tiga kanal.
- Ukuran input diubah menjadi 128 × 128.
- Normalisasi menggunakan mean dan standar deviasi ImageNet.
- Seluruh backbone dibekukan pada awal pelatihan.
- Dua blok fitur terakhir dibuka untuk fine-tuning.
- Classification head diganti menjadi layer Linear dengan 10 keluaran kelas.
- Optimizer: AdamW.
- Learning rate: 0.0001.
- Weight decay: 0.0001.
- Epoch: 10.
- Batch size: 16.
- Loss: CrossEntropyLoss.
- Perangkat: CPU laptop.

## 2. Ablation Study Sprint 2

Setiap variasi ablation dijalankan menggunakan satu seed. Metrik yang digunakan adalah akurasi validasi dan Macro F1.

### 2.1 Pengaruh Koreksi Label (+2)

Membandingkan protokol sebelum dan sesudah koreksi label peristiwa.

| Variasi | Pergeseran label | Seed | Akurasi validasi | Macro F1 |
|---|---:|---:|---:|---:|
| A0 — Sebelum koreksi | 0 | 1 | 11,43% | 5,48% |
| A1 — Sesudah koreksi | +2 | 1 | 29,41% | 20,58% |

**Kesimpulan:** Pada eksperimen seed 1, koreksi label +2 menghasilkan peningkatan akurasi sebesar 17,98 poin persentase dan Macro F1 sebesar 15,10 poin persentase. Jumlah sampel validasi berbeda (35 dan 34), sehingga perbandingan ini bersifat indikatif, bukan perbandingan berpasangan.

### 2.2 Pengaruh Augmentasi Time-Shift

Membandingkan pelatihan tanpa augmentasi dan dengan augmentasi pergeseran waktu.

| Variasi | Augmentasi | Seed | Akurasi validasi | Macro F1 |
|---|---|---:|---:|---:|
| N0 | Tidak ada | 1 | 29,41% | 20,58% |
| N1 | Time-shift ±5 frame | 1 | 20,59% | 15,12% |

**Kesimpulan:** Time-shift belum meningkatkan performa pada seed 1. Oleh karena itu, konfigurasi tanpa augmentasi dipilih untuk eksperimen tiga seed.

**Keterbatasan:** Augmentasi pencampuran fan-noise belum dilakukan karena segmen noise murni belum terverifikasi. Data kondisi kipas saat ujaran berlangsung tidak dianggap sebagai noise murni.

## 3. Evaluasi Konfigurasi Terpilih

Konfigurasi terpilih menggunakan protokol sesudah koreksi label (+2), tanpa augmentasi, dan dua blok fitur terakhir yang di-fine-tune.

| Seed | Akurasi per penutur | Macro F1 | Durasi |
|---:|---:|---:|---:|
| 1 | 29,41% | 20,58% | 32,79 detik |
| 2 | 17,65% | 6,84% | 48,16 detik |
| 3 | 11,76% | 4,72% | 86,97 detik |
| **Rata-rata ± SD** | **19,61% ± 8,99%** | **10,71% ± 8,61%** | **55,97 detik** |

SD dihitung menggunakan sample standard deviation (ddof=1).

Validasi dilakukan pada penutur P06. Akurasi per penutur sama dengan akurasi validasi keseluruhan karena hanya satu penutur yang menjadi kelompok validasi.

**Kesimpulan:** Performa model masih rendah dan bervariasi antar-seed. Hasil ini dicatat apa adanya sebagai keterbatasan eksperimen, bukan diklaim sebagai model dengan performa tinggi.

## 4. Integritas Data dan Batas Evaluasi

- Data Sprint 2 menggunakan data yang telah tersedia; tidak ada rekaman baru.
- `data_hash`: `48313c67f251833a4a64482f77e6cd34`.
- Nilai hash sesuai dengan MANIFEST tim.
- Validasi menggunakan kelompok penutur P06.
- Kelompok uji tidak digunakan dalam eksperimen ini.
- Seluruh hasil mencatat `n_test = 0`.
- Tidak menjalankan opsi `--final`.

## 5. Berkas Hasil

Hasil eksperimen disimpan pada:

- `results/123450034/metrics_sebelum_tidak_seed1.json`
- `results/123450034/metrics_sesudah_tidak_seed1.json`
- `results/123450034/metrics_sesudah_tidak_seed2.json`
- `results/123450034/metrics_sesudah_tidak_seed3.json`
- `results/123450034/metrics_sesudah_time-shift_seed1.json`

Prediksi validasi setiap eksperimen disimpan pada berkas `pred_val_*.npy` dengan tag yang sesuai.
