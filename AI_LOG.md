# AI_LOG — Tim 12 (SmartDesk)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-10-30 | 122450044 | ChatGPT | Contoh boilerplate fungsi ekstraksi Log-mel 64 pita dengan Librosa untuk audio 16 kHz | Menyesuaikan parameter `n_mels=64`, `n_fft=1024`, dan `hop_length` agar menghasilkan dimensi array yang pas untuk durasi 1 detik sesuai spesifikasi meja uji |
| 2026-11-11 | 123450053 | ChatGPT | Contoh kode dasar klasifikasi sekuens dengan `nn.GRU` di PyTorch | Menyesuaikan ukuran input menjadi `[32, 64]` (32 frame waktu, 64 pita mel), output menjadi 10 kelas, menambahkan `clip_grad_norm_`, serta menyambungkannya ke `src.protokol.data.muat()` dan `src.common.evaluate` |
| 2026-11-26 | 123450034 | ChatGPT | Contoh skrip transfer learning dan eksperimen ablation (freeze/unfreeze) di PyTorch | Menyesuaikan layer output menjadi 10 kelas, menyambungkannya ke `src.protokol.data.muat()` dan `src.common.evaluate`, serta menyimpan hasil metrik ke `results/123450034/` |
| 2026-12-07 | 123450083 | Antigravity (Gemini) | Membantu menjalankan eksperimen ablation & 3-seed Transformer (`#26`) serta pembanding Non-DL (`#28`), memperbaiki bug format `--durasi` pada `baseline_non_dl.py`, dan merangkum tabel hasil ke `models/123450083/catatan.md` | Memverifikasi `data_hash` protokol Sprint 2 (`48313c67f251833a4a64482f77e6cd34`), memilih konfigurasi akhir Transformer (`geser=2, laju=efektif, augmentasi=tidak`) dan Non-DL (`logmel + balanced`) berdasarkan hasil validasi, serta memeriksa langsung seluruh angka metrik di `results/` |
