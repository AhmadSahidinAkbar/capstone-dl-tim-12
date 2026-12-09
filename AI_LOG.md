# AI_LOG — Tim 12 (SmartDesk)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-10-30 | 122450044 | ChatGPT | Contoh boilerplate fungsi ekstraksi Log-mel 64 pita dengan Librosa untuk audio 16 kHz | Menyesuaikan parameter `n_mels=64`, `n_fft=1024`, dan `hop_length` agar menghasilkan dimensi array yang pas untuk durasi 1 detik sesuai spesifikasi meja uji |
| 2026-11-11 | 123450053 | ChatGPT | Contoh kode dasar klasifikasi sekuens dengan `nn.GRU` di PyTorch | Menyesuaikan ukuran input menjadi `[32, 64]` (32 frame waktu, 64 pita mel), output menjadi 10 kelas, menambahkan `clip_grad_norm_`, serta menyambungkannya ke `src.protokol.data.muat()` dan `src.common.evaluate` |
| 2026-11-26 | 123450034 | ChatGPT | Contoh skrip transfer learning dan eksperimen ablation (freeze/unfreeze) di PyTorch | Menyesuaikan layer output menjadi 10 kelas, menyambungkannya ke `src.protokol.data.muat()` dan `src.common.evaluate`, serta menyimpan hasil metrik ke `results/123450034/` |
| 2026-12-07 | 123450094 | Antigravity / Gemini | Membantu menjalankan eksperimen ablation & 3-seed AE (#27), ekspor purwarupa B-min (#30), dan sinkronisasi git | Memverifikasi langsung `data_hash`, metrik `kipas 0` vs `kipas 255`, serta memisahkan commit #27 dan #30 sesuai alur panduan tim |
| 2026-12-09 | 122450044 | ChatGPT / Codex | Audit bukti Sprint 2 dan penyusunan laporan tim #32 | Tim dapat menelusuri angka ke tabel integrasi dan catatan kartu; draf disesuaikan dengan memisahkan hasil run yang berbeda dan menjelaskan batas validasi satu penutur. |
| 2026-12-09 21.24 WIB (waktu pencatatan) | 123450083 (Nadya) | Menunggu konfirmasi | Kartu #26 Transformer dan #28 pembanding non-DL | Penggunaan AI dan perubahan dari keluarannya belum dikonfirmasi. |
