# Protokol evaluasi tim — Tim 12: Perintah suara pengendali meja

| Butir | Isi |
|---|---|
| Kasus | Mengenali 10 kata perintah dari ucapan, dengan kipas sebagai bising |
| Sumber dataset | Label: sesi meja `web-20261116-175659-113b + sesi-20261116-175655` (16 Nov 2026). Audio: rekaman web `web-20261116-175659-113b` (laptop tim, peramban). Berkas + sha256 di `data/MANIFEST.json` |
| Jenis tugas (`TUGAS`) | klasifikasi 10 kelas |
| Label | kata kondisi ke-(j−2) untuk peristiwa ucapan di kondisi ke-j (geser isyarat +2; uji pencocokan 0,50 vs ≤ 0,10) |
| Masukan | log-mel 64 pita, jendela 1 s di sekitar pusat peristiwa ucapan |
| Penyimpangan dari rencana | contoh dari peristiwa ucapan (bukan potongan per kondisi); audio dari rekaman web; tanpa kelas "diam/lain" |
| Satuan pemisahan | **Penutur**: uji P01, P02; validasi P06; latih P03, P04, P05 (`split.indeks` seed 2026) |
| Ukuran latih / validasi / uji | 110 / 34 / 73 kata |
| Metrik utama | akurasi per penutur (rata-rata akurasi tiap penutur); macro-F1; per keadaan kipas |
| Praproses | normalisasi per pita dari data latih saja |
| Anggaran komputasi | ≤ 20 menit CPU laptop per jalur per seed |
| Evaluasi data uji | Sekali, sprint terakhir |
| `data_hash` | `48313c67f251833a4a64482f77e6cd34` |

## Perubahan dari Sprint 1 (Koreksi Protokol #29)

1. **Sumber & Bentuk Masukan:** Beralih dari `data/audio_primer_16khz.npz` (`[N, 64, 32]`) ke rekaman web kontinu `web-20261116-175659-113b` + label `sesi-20261116-175655` pada laju sampel efektif (`~47240 Hz`), menghasilkan log-mel `[N, 1, 64, 98]`.
2. **Koreksi Label (+2):** Label kata diambil pada kondisi ke-`(j - 2)` untuk peristiwa ucapan di kondisi ke-`j` (`GESER_ISYARAT = 2`).
3. **Pemisahan Per Penutur (Anti-Leakage):** Beralih dari split acak menjadi split per penutur (`latih: P03, P04, P05` = 110 kata; `val: P06` = 34 kata; `uji: P01, P02` = 73 kata belum disentuh).
4. **Sakelar Ablation di `src/protokol/data.py`:**
   - `geser_isyarat=0` (`A0`, tanpa geser) vs `geser_isyarat=2` (`A1`, default Sprint 2).
   - `kontinu=False` (`R0`, 48000 Hz header) vs `kontinu=True` (`R1`, ~47240 Hz kontinu, default Sprint 2).

## Batas protokol ini

Peristiwa ucapan + geser tetap tidak sempurna: sebagian kondisi tidak menghasilkan peristiwa, sebagian peristiwa
mungkin dua kata yang tergabung. Sebagian kecil label latih kemungkinan salah.
