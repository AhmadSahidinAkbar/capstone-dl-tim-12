# Mutu data (label sesi meja + audio rekaman web)

Dibangkitkan `python -m src.protokol.mutu`.

## Kelengkapan

| Pemeriksaan | Hasil |
|---|---|
| Jumlah kondisi | 360 |
| Kondisi per partisipan | P01 60, P02 60, P03 60, P04 60, P05 60, P06 60 |
| Peristiwa ucapan / contoh berlabel | 220 / 217 |
| Contoh per kelas | nyalakan 21, matikan 25, kipas 25, lampu 24, pompa 25, naik 15, turun 19, berhenti 19, ya 21, batal 23 |

## Uji geser label isyarat (1-NN DTW di dalam penutur)

| Geser | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Ketepatan | 0.10 | 0.08 | 0.50 | 0.10 | 0.05 |

## Temuan

- **Label isyarat paling cocok pada geser +2 kondisi** (pencocokan ucapan di dalam penutur: geser 0 → 0.10, geser 1 → 0.08, geser 2 → 0.50, geser 3 → 0.10, geser 4 → 0.05; acak 0.10). Protokol memakai geser +2.
- Peristiwa ucapan per partisipan dibanding kondisi: P01 38/60, P02 36/60, P03 36/60, P04 40/60, P05 35/60, P06 35/60. 3 peristiwa dikeluarkan (label jatuh di luar blok partisipan).
- Rekaman web lewat peramban (Microphone (NYK NEMESIS USB MIC) (0bda:5825)): lantai bising pita ucapan ±-54.1 dBFS (peredam bising peramban). Jam disamakan dengan komputer meja (±239 ms); rekaman mulai 10.1 s sebelum kondisi pertama, berakhir 7.3 s setelah kondisi terakhir.
- Laju sampel efektif rekaman web 47240 Hz (berkas menulis 48000). Bila dipetakan dengan 48000, waktu tampak 'bercelah' total 18.9 s di antara potongan 60 s, padahal gelombangnya bersambung. Audio dibaca sebagai satu aliran dengan laju efektif (`sesi.Audio(kontinu=True)`).
- Wi-Fi ESP32 putus 0 kali (audio web tidak terdampak).
