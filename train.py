import copy
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch import Tensor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import extract_logits


class Focal_Loss(nn.Module):
    """Opsional Focal Loss (tersedia via --loss focal; default paper adalah CrossEntropyLoss)."""

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs: Tensor, targets: Tensor, alpha: Optional[Tensor] = None) -> Tensor:
        ce = F.cross_entropy(
            inputs, targets, reduction="none", label_smoothing=self.label_smoothing
        )
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        if alpha is not None:
            alpha_t = alpha.to(inputs.device)[targets]
            focal = alpha_t * focal
        return focal.mean()


def _build_optimizer(model, optimizer_name: str, lr: float, weight_decay: float, momentum: float):
    opt = optimizer_name.lower()
    if opt == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            nesterov=True,
            weight_decay=weight_decay,
        )
    raise ValueError(f"Optimizer tidak dikenal: {optimizer_name}. Pilih: adam, adamw, sgd")


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    model_name: str,
    epochs: int = 120,
    lr: float = 1e-3,
    loss_type: str = "ce",
    optimizer_name: str = "adam",
    weight_decay: float = 0.0,
    momentum: float = 0.9,
    label_smoothing: float = 0.0,
    eta_min: float = 0.0,
    weighted_class=None,
    save_dir: str = "results",
    run_tag: Optional[str] = None,
    resume: bool = False,
):
    """
    Training loop + validasi sesuai Table I paper:
    - Default: CrossEntropyLoss, Adam (lr=1e-3), CosineAnnealingLR, 120 epochs,
      best checkpoint berdasarkan validation accuracy tertinggi.
    - Mendukung auto-checkpoint & --resume agar aman bila sesi terputus.
    """
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = run_tag or model_name

    use_focal = loss_type.lower() == "focal"
    if use_focal:
        criterion = Focal_Loss(gamma=2.0, label_smoothing=label_smoothing)
        alpha_tensor = (
            torch.tensor(weighted_class, dtype=torch.float32, device=device)
            if weighted_class is not None
            else None
        )
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        alpha_tensor = None

    optimizer = _build_optimizer(model, optimizer_name, lr, weight_decay, momentum)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)

    log_file = out_dir / f"training_{tag}.log"
    ckpt_file = out_dir / f"best_model_{tag}.pt"
    resume_file = out_dir / f"last_state_{tag}.pt"

    start_epoch = 0
    best_model = copy.deepcopy(model)
    best_val_acc = -1.0
    best_epoch = 0
    history = {"loss": [], "acc": [], "val_loss": [], "val_acc": [], "lr": []}

    if resume and resume_file.exists():
        state = torch.load(resume_file, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"])
        best_val_acc = float(state["best_val_acc"])
        best_epoch = int(state["best_epoch"])
        history = state["history"]
        if ckpt_file.exists():
            best_model.load_state_dict(torch.load(ckpt_file, map_location=device, weights_only=True))
        print(
            f"\nResuming Training [{tag}] from Epoch {start_epoch + 1}/{epochs} "
            f"(best_val_acc={best_val_acc:.4f} at Ep {best_epoch})"
        )
    else:
        print(
            f"\nStart Training [{tag}] | loss={loss_type} (ls={label_smoothing}) | "
            f"opt={optimizer_name} (lr={lr}, wd={weight_decay}) | epochs={epochs}"
        )
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(
                f"Model={model_name} | Tag={tag} | Loss={loss_type} | LS={label_smoothing} | "
                f"Opt={optimizer_name} | LR={lr} | WD={weight_decay} | Epochs={epochs}\n"
            )

    for epoch in range(start_epoch, epochs):
        t_ep = time.time()
        model.train()
        running_loss = torch.zeros(1, device=device)
        correct = torch.zeros(1, device=device, dtype=torch.long)
        total = 0

        for inputs, labels in train_loader:
            if inputs.device != device:
                inputs = inputs.to(device, non_blocking=True)
            if labels.device != device:
                labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = extract_logits(model(inputs), model_name)
            loss = criterion(outputs, labels, alpha_tensor) if use_focal else criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            bs = labels.size(0)
            running_loss += loss.detach() * bs
            correct += (outputs.argmax(1) == labels).sum()
            total += bs

        scheduler.step()
        avg_loss = (running_loss / total).item()
        accuracy = (correct.float() / total).item()

        model.eval()
        val_loss_sum = torch.zeros(1, device=device)
        correct_val = torch.zeros(1, device=device, dtype=torch.long)
        total_val = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                if inputs.device != device:
                    inputs = inputs.to(device, non_blocking=True)
                if labels.device != device:
                    labels = labels.to(device, non_blocking=True)
                outputs = extract_logits(model(inputs), model_name)
                loss = criterion(outputs, labels, alpha_tensor) if use_focal else criterion(outputs, labels)
                bs = labels.size(0)
                val_loss_sum += loss * bs
                correct_val += (outputs.argmax(1) == labels).sum()
                total_val += bs

        avg_val_loss = (val_loss_sum / total_val).item()
        val_acc = (correct_val.float() / total_val).item()
        cur_lr = scheduler.get_last_lr()[0]

        history["loss"].append(avg_loss)
        history["acc"].append(accuracy)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(cur_lr)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_model = copy.deepcopy(model)
            torch.save(best_model.state_dict(), ckpt_file)

        torch.save(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
                "history": history,
            },
            resume_file,
        )

        ep_time = time.time() - t_ep
        log_line = (
            f"Epoch [{epoch + 1:3d}/{epochs}]  "
            f"Loss: {avg_loss:.4f}  Acc: {accuracy:.4f}  "
            f"Val_Loss: {avg_val_loss:.4f}  Val_Acc: {val_acc:.4f}  "
            f"LR: {cur_lr:.2e}  Time: {ep_time:.1f}s"
        )
        print(log_line)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(log_line + "\n")

    if resume_file.exists():
        resume_file.unlink()
    pd.DataFrame(history).to_csv(out_dir / f"history_{tag}.csv", index=False)
    print(f"\nBest Val Acc: {best_val_acc:.4f} ({best_val_acc * 100:.2f}%) at Epoch {best_epoch}")
    print(f"Checkpoint saved -> {ckpt_file}")

    history["best_epoch"] = best_epoch
    return best_model, best_val_acc, history, str(log_file)


def plot_training_curves(history, tag: str, save_dir: str = "results"):
    """Plot loss & accuracy curves dan simpan ke save_dir."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_epoch = history.get("best_epoch", None)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history["loss"], label="Train Loss")
    axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title=f"{tag} — Loss Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["acc"], label="Train Acc")
    axes[1].plot(history["val_acc"], label="Val Acc")
    if best_epoch:
        axes[1].axvline(best_epoch - 1, color="red", linestyle="--", alpha=0.6, label=f"Best Ep {best_epoch}")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", title=f"{tag} — Accuracy Curve")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = out_dir / f"training_curves_{tag}.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved -> {out_path}")
