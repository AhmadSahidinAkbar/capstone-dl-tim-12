"""Transfer Learning MobileNetV3 Small untuk Sprint 2."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data
from src.common import manifest, split

NIM = "123450034"
JALUR = "tl"


def latih_dan_prediksi(seed, protokol, augmentasi):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import (
        mobilenet_v3_small,
        MobileNet_V3_Small_Weights,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)

    if protokol == "sebelum":
        Xtr, ytr, Xva, yva, _, _ = data.muat(
            standar=True, geser_isyarat=0, kontinu=False
        )
    else:
        Xtr, ytr, Xva, yva, _, _ = data.muat(
            standar=True, geser_isyarat=2, kontinu=True
        )

    def siapkan_tensor(X):
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[:, np.newaxis, :, :]
        if arr.ndim != 4:
            raise ValueError(f"Bentuk input tidak sesuai: {arr.shape}")
        return torch.tensor(arr, dtype=torch.float32)

    X_train = siapkan_tensor(Xtr)
    y_train = torch.tensor(
        np.asarray(ytr, dtype=np.int64), dtype=torch.long
    )
    X_val = siapkan_tensor(Xva)

    class SpectrogramMobileNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = mobilenet_v3_small(
                weights=MobileNet_V3_Small_Weights.DEFAULT
            )

            for param in self.backbone.features.parameters():
                param.requires_grad = False

            for block in self.backbone.features[-2:]:
                for param in block.parameters():
                    param.requires_grad = True

            jumlah_fitur = self.backbone.classifier[-1].in_features
            self.backbone.classifier[-1] = nn.Linear(jumlah_fitur, 10)

            self.register_buffer(
                "mean",
                torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            )
            self.register_buffer(
                "std",
                torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            )

        def forward(self, x):
            x = torch.sigmoid(x)
            x = x.repeat(1, 3, 1, 1)
            x = F.interpolate(
                x, size=(128, 128),
                mode="bilinear", align_corners=False
            )
            x = (x - self.mean) / self.std
            return self.backbone(x)

    def geser_waktu(batch, batas=5):
        hasil = batch.clone()
        panjang = hasil.shape[-1]

        for i in range(len(hasil)):
            langkah = int(
                torch.randint(-batas, batas + 1, (1,)).item()
            )
            if langkah > 0:
                hasil[i, ..., langkah:] = batch[i, ..., :panjang-langkah]
                hasil[i, ..., :langkah] = 0
            elif langkah < 0:
                hasil[i, ..., :panjang+langkah] = batch[i, ..., -langkah:]
                hasil[i, ..., panjang+langkah:] = 0

        return hasil

    model = SpectrogramMobileNet()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.0001,
        weight_decay=0.0001,
    )

    model.train()
    for epoch in range(10):
        urutan = np.random.permutation(len(X_train))

        for awal in range(0, len(urutan), 16):
            indeks = urutan[awal:awal + 16]
            xb = X_train[indeks]
            yb = y_train[indeks]

            if augmentasi == "time-shift":
                xb = geser_waktu(xb)

            optimizer.zero_grad()
            prediksi = model(xb)
            loss = nn.functional.cross_entropy(prediksi, yb)
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch + 1}/10 selesai")

    model.eval()
    with torch.no_grad():
        pred = model(X_val).argmax(1).cpu().numpy()

    return pred, np.asarray(yva)


def hitung_metrik(y, pred):
    y = np.asarray(y).astype(np.int64).ravel()
    pred = np.asarray(pred).astype(np.int64).ravel()

    if len(y) != len(pred):
        raise ValueError(
            f"Jumlah label ({len(y)}) dan prediksi ({len(pred)}) berbeda"
        )

    akurasi = float((y == pred).mean())
    kelas = np.unique(np.concatenate([y, pred]))
    skor_f1 = []

    for c in kelas:
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        penyebut = 2 * tp + fp + fn
        skor_f1.append(2 * tp / penyebut if penyebut else 0.0)

    return {
        "val_acc": round(akurasi, 6),
        "val_macro_f1": round(float(np.mean(skor_f1)), 6),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--protokol",
        choices=["sebelum", "sesudah"],
        default="sesudah",
    )
    parser.add_argument(
        "--augmentasi",
        choices=["tidak", "time-shift"],
        default="tidak",
    )
    parser.add_argument("--perangkat", default="cpu laptop")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()

    if args.final:
        parser.error("Jangan gunakan --final pada eksperimen Sprint 2.")

    mulai = time.time()
    pred, y_val = latih_dan_prediksi(
        args.seed, args.protokol, args.augmentasi
    )
    durasi = time.time() - mulai
    metrik = hitung_metrik(y_val, pred)
    metrik.update(
        data.metrik_tim(
            y_val,
            pred,
            geser_isyarat=0 if args.protokol == "sebelum" else 2,
            kontinu=args.protokol != "sebelum",
        )
    )

    tag = f"{args.protokol}_{args.augmentasi}_seed{args.seed}"
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / f"pred_val_{tag}.npy", pred)

    hasil = {
        "metrik": metrik,
        "seed": int(args.seed),
        "data_hash": manifest.data_hash(
            f"split:{split.SEED_SPLIT}".encode()
        ),
        "perangkat": args.perangkat,
        "model": JALUR,
        "arsitektur": "MobileNetV3 Small pretrained ImageNet",
        "n_val": int(len(y_val)),
        "n_test": 0,
        "durasi_detik": round(durasi, 2),
        "protokol": args.protokol,
        "augmentasi": args.augmentasi,
    }

    berkas = out / f"metrics_{tag}.json"
    berkas.write_text(
        json.dumps(hasil, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(hasil, indent=2, ensure_ascii=False))
    print(f"Hasil disimpan: {berkas.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
