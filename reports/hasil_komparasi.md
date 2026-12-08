# Hasil komparasi (dibangkitkan run_all.py)

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | mlp dosen | 1 | 0.1176 | 0.0211 | — | 0 | cpu laptop |
| baseline_non_dl | non_dl | 1 | 0.4118 | 0.2818 | — | 1 | cpu laptop |
| baseline_non_dl | non_dl | 2 | 0.4118 | 0.2818 | — | 0 | cpu laptop |
| baseline_non_dl | non_dl | 3 | 0.4118 | 0.2818 | — | 0 | cpu laptop |
| 122450044 | cnn | 1 | 0.3824 | 0.2500 | nan | 7 | cpu laptop |
| 122450044 | cnn | 2 | 0.2647 | 0.1910 | nan | 7 | cpu laptop |
| 122450044 | cnn | 3 | 0.2941 | 0.2105 | nan | 15 | cpu laptop |
| 123450034 | tl | 1 | 0.2941 | 0.2058 | nan | 33 | cpu laptop |
| 123450034 | tl | 2 | 0.1765 | 0.0684 | nan | 32 | cpu laptop |
| 123450034 | tl | 3 | 0.1176 | 0.0472 | nan | 57 | cpu laptop |
| 123450053 | rnn | 1 | 0.1765 | 0.1373 | nan | 120 | cpu laptop |
| 123450053 | rnn | 2 | 0.3529 | 0.3457 | nan | 55 | cpu laptop |
| 123450053 | rnn | 3 | 0.2941 | 0.2733 | nan | 83 | cpu laptop |
| 123450083 | trf | 1 | 0.3235 | 0.2061 | nan | 93 | cpu laptop |
| 123450083 | trf | 2 | 0.2941 | 0.1965 | nan | 134 | cpu laptop |
| 123450083 | trf | 3 | 0.2353 | 0.1819 | nan | 91 | cpu laptop |
| 123450094 | ae | 1 | 0.4706 | 0.3996 | nan | 34 | cpu laptop |
| 123450094 | ae | 2 | 0.4706 | 0.3752 | nan | 34 | cpu laptop |
| 123450094 | ae | 3 | 0.4706 | 0.4118 | nan | 9 | cpu laptop |

## Ringkasan Rerata ± Simpangan Baku

| NIM | Model | n_seed | val_acc (rerata ± sb) | val_macro_f1 (rerata ± sb) |
|---|---|---:|---|---|
| baseline | mlp dosen | 1 | 0.1176 ± 0.0000 | 0.0211 ± 0.0000 |
| baseline_non_dl | non_dl | 3 | 0.4118 ± 0.0000 | 0.2818 ± 0.0000 |
| 122450044 | cnn | 3 | 0.3137 ± 0.0612 | 0.2171 ± 0.0301 |
| 123450034 | tl | 3 | 0.1961 ± 0.0899 | 0.1071 ± 0.0861 |
| 123450053 | rnn | 3 | 0.2745 ± 0.0899 | 0.2521 ± 0.1058 |
| 123450083 | trf | 3 | 0.2843 ± 0.0449 | 0.1948 ± 0.0122 |
| 123450094 | ae | 3 | 0.4706 ± 0.0000 | 0.3956 ± 0.0186 |
