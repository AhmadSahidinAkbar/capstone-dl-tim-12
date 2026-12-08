# Analisis validasi (seed 1)

Validasi = partisipan P06 (34 peristiwa).

| Ukuran | 122450044 | 123450034 | 123450053 | 123450083 | 123450094 | baseline starter | baseline_non_dl |
|---|---|---|---|---|---|---|---|
| **Akurasi per penutur** | **0.29** | **0.29** | **0.29** | **0.24** | **0.47** | **0.12** | **0.41** |
| akurasi · kipas 0 | 0.20 | 0.35 | 0.25 | 0.20 | 0.45 | 0.15 | 0.40 |
| akurasi · kipas 255 | 0.43 | 0.21 | 0.36 | 0.29 | 0.50 | 0.07 | 0.43 |
| F1 nyalakan | 0.00 | 0.47 | 0.00 | 0.50 | 0.57 | 0.21 | 0.00 |
| F1 matikan | 0.47 | 0.42 | 0.33 | 0.00 | 0.75 | 0.00 | 0.40 |
| F1 kipas | 0.33 | 0.00 | 0.29 | 0.20 | 0.50 | 0.00 | 0.55 |
| F1 lampu | 0.29 | 0.00 | 0.36 | 0.33 | 0.33 | 0.00 | 0.57 |
| F1 pompa | 0.50 | 0.00 | 0.67 | 0.29 | 0.80 | 0.00 | 0.61 |
| F1 naik | 0.00 | 0.00 | 0.25 | 0.00 | 0.00 | 0.00 | 0.00 |
| F1 turun | 0.00 | 0.00 | 0.00 | 0.50 | 0.36 | 0.00 | 0.40 |
| F1 berhenti | 0.33 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| F1 ya | 0.00 | 0.67 | 0.50 | 0.00 | 0.80 | 0.00 | 0.00 |
| F1 batal | 0.18 | 0.50 | 0.33 | 0.00 | 0.00 | 0.00 | 0.29 |

Paling sering tertukar (benar→tebakan):
- 122450044: nyalakan→matikan (4), kipas→batal (2), turun→berhenti (2)
- 123450034: kipas→matikan (3), pompa→matikan (3), lampu→matikan (2)
- 123450053: nyalakan→turun (3), matikan→turun (3), kipas→naik (2)
- 123450083: pompa→lampu (3), nyalakan→berhenti (2), ya→lampu (2)
- 123450094: batal→turun (3), nyalakan→turun (2), berhenti→kipas (1)
- baseline starter: pompa→nyalakan (6), matikan→nyalakan (5), kipas→nyalakan (4)
- baseline_non_dl: berhenti→kipas (2), nyalakan→matikan (2), naik→matikan (2)
