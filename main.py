import argparse
import gc
import json
from collections import Counter
from pathlib import Path

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import preprocessing
from preprocessing import (
    load_and_filter_data,
    augment_data,
    build_eval_arrays,
    create_dataloaders,
    set_seed,
)
from model import create_model
from train import train_model, plot_training_curves
from test import evaluate_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproduksi & Eksperimen Klasifikasi Plankton WHOI (81 kelas, 64x64 grayscale)"
    )
    # Model & protokol Table I paper (default persis paper)
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Nama model: Si-Recon, Si-DSC, linet, efficientnet, shufflenet, mobilenet, yolo, HySwinFormer",
    )
    parser.add_argument("--epoch", type=int, default=120, help="Jumlah epoch (Table I paper: 120)")
    parser.add_argument("--size", type=int, default=64, help="Ukuran citra input persegi (paper: 64)")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size (laporan: 512; Table I paper: 16)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (Table I paper: 1e-3)")
    parser.add_argument("--seed", type=int, default=13, help="Random seed (Table I paper: 13)")

    # Dataset split protokol paper (81 kelas: 100 train / 15 val / 25 test = 11.340 gambar)
    parser.add_argument("--min-train-samples", type=int, default=100, help="Ambang minimal sampel per kelas di train")
    parser.add_argument("--train-per-class", type=int, default=100, help="Sampel train per kelas (paper: 100)")
    parser.add_argument("--val-per-class", type=int, default=15, help="Sampel val per kelas (paper: 15)")
    parser.add_argument("--test-per-class", type=int, default=25, help="Sampel test per kelas (paper: 25)")

    # Opsi eksperimen peningkatan kinerja
    parser.add_argument("--loss", type=str, default="ce", choices=["ce", "focal"], help="Loss function (default: ce)")
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw", "sgd"], help="Optimizer (default: adam)")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Weight decay (default: 0.0)")
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum untuk SGD (default: 0.9)")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing (default: 0.0)")
    parser.add_argument("--eta-min", type=float, default=0.0, help="eta_min untuk CosineAnnealingLR (default: 0.0)")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout head untuk eksperimen regularisasi (default: 0.0)")
    parser.add_argument(
        "--square-pad",
        action="store_true",
        help="Gunakan border-median square padding sebelum resize 64x64 (Exp-1/2/3)",
    )

    # Output
    parser.add_argument("--save-dir", type=str, default="results", help="Direktori output hasil training & evaluasi")
    parser.add_argument("--run-name", type=str, default="", help="Suffix nama eksperimen (opsional)")
    parser.add_argument("--resume", action="store_true", help="Lanjutkan training dari last_state_*.pt jika tersedia")
    return parser.parse_args()


def _save_dist_plot(data_split, title: str, out_path: Path):
    counts = Counter([d["label"] for d in data_split])
    xs = sorted(counts.keys())
    ys = [counts[k] for k in xs]
    plt.figure(figsize=(10, 4))
    plt.bar(xs, ys, color="orange", alpha=0.75, edgecolor="black")
    plt.xlabel("Class Index")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    args = parse_args()
    preprocessing.SIZE = args.size

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_tag = f"{args.model}_{args.run_name}" if args.run_name else args.model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device       : {device}")
    if torch.cuda.is_available():
        print(f"GPU                : {torch.cuda.get_device_name(0)}")
    print(f"Run Tag            : {run_tag}")
    print(f"Output Dir         : {out_dir.resolve()}")

    set_seed(args.seed)

    # ── Load & filter data (81 kelas, 100/15/25) ───────────────────────────────
    from datasets import load_dataset
    ds = load_dataset("nf-whoi/whoi-plankton-small")

    data_train, data_test, data_val, new_to_name, new_map_label = load_and_filter_data(
        ds,
        min_train_samples=args.min_train_samples,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        test_per_class=args.test_per_class,
    )
    del ds
    gc.collect()

    num_classes = len(new_to_name)
    with open(out_dir / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in new_to_name.items()}, f, indent=2)

    _save_dist_plot(data_train, f"Train Distribution ({num_classes} classes)", out_dir / f"dist_train_{run_tag}.png")
    _save_dist_plot(data_val, f"Val Distribution ({num_classes} classes)", out_dir / f"dist_val_{run_tag}.png")
    _save_dist_plot(data_test, f"Test Distribution ({num_classes} classes)", out_dir / f"dist_test_{run_tag}.png")

    # Hitung bobot kelas terurut 0..num_classes-1 (dipakai hanya jika --loss focal)
    train_counts = Counter([d["label"] for d in data_train])
    weighted_class = [
        len(data_train) / (num_classes * train_counts[i]) for i in range(num_classes)
    ]

    # ── Augmentasi train (7x) & konversi val/test ──────────────────────────────
    tr_pair = augment_data(data_train, size=args.size, square_pad=args.square_pad, seed=args.seed)
    va_pair = build_eval_arrays(data_val, size=args.size, square_pad=args.square_pad)
    te_pair = build_eval_arrays(data_test, size=args.size, square_pad=args.square_pad)
    del data_train, data_val, data_test
    gc.collect()

    train_loader, val_loader, test_loader = create_dataloaders(
        tr_pair, va_pair, te_pair, batch_size=args.batch_size, seed=args.seed, device=device
    )

    # ── Model ──────────────────────────────────────────────────────────────────
    set_seed(args.seed)
    model = create_model(
        args.model, num_classes, device, input_size=args.size, dropout=args.dropout
    )

    # ── Training ───────────────────────────────────────────────────────────────
    best_model, best_val_acc, history, log_file = train_model(
        model,
        train_loader,
        val_loader,
        device,
        args.model,
        epochs=args.epoch,
        lr=args.lr,
        loss_type=args.loss,
        optimizer_name=args.optimizer,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        label_smoothing=args.label_smoothing,
        eta_min=args.eta_min,
        weighted_class=weighted_class,
        save_dir=str(out_dir),
        run_tag=run_tag,
        resume=args.resume,
    )

    plot_training_curves(history, run_tag, save_dir=str(out_dir))

    # ── Evaluasi Test Set & Export ONNX ────────────────────────────────────────
    evaluate_model(
        best_model,
        test_loader,
        device,
        args.model,
        log_file,
        size=args.size,
        save_dir=str(out_dir),
        run_tag=run_tag,
        label_names=new_to_name,
    )
