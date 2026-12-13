import copy
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report,
)

from model import extract_logits


def evaluate_model(
    model,
    test_loader,
    device,
    model_name: str,
    log_file: str,
    size: int = 64,
    save_dir: str = "results",
    run_tag: Optional[str] = None,
    label_names: Optional[dict] = None,
):
    """
    Evaluasi model pada test set sesuai Eq. (1)-(5) paper:
    Accuracy, Macro Recall, Macro F1-Score, Macro Specificity, Macro ROC-AUC (OvR).
    Menyimpan preds_*.npz (untuk McNemar's test), per_class_*.csv, metrics_*.json,
    confusion matrix, macro ROC curve, dan export ONNX.
    """
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = run_tag or model_name

    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for inputs, labels in test_loader:
            if inputs.device != device:
                inputs = inputs.to(device, non_blocking=True)
            outputs = extract_logits(model(inputs), model_name)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    num_classes = all_probs.shape[1]

    # Simpan prediksi mentah untuk uji statistik McNemar (Table III & Eq. 6)
    preds_path = out_dir / f"preds_{tag}.npz"
    np.savez_compressed(
        preds_path,
        y_true=all_labels,
        y_pred=all_preds,
        y_prob=all_probs,
    )
    print(f"Raw predictions saved -> {preds_path}")

    test_acc = float((all_preds == all_labels).mean())
    cm = confusion_matrix(all_labels, all_preds, labels=range(num_classes))

    recall_per_class = recall_score(
        all_labels, all_preds, average=None, labels=range(num_classes), zero_division=0
    )
    recall_macro = float(
        recall_score(all_labels, all_preds, average="macro", labels=range(num_classes), zero_division=0)
    )
    recall_weighted = float(
        recall_score(all_labels, all_preds, average="weighted", labels=range(num_classes), zero_division=0)
    )

    f1_per_class = f1_score(
        all_labels, all_preds, average=None, labels=range(num_classes), zero_division=0
    )
    f1_macro = float(
        f1_score(all_labels, all_preds, average="macro", labels=range(num_classes), zero_division=0)
    )
    f1_weighted = float(
        f1_score(all_labels, all_preds, average="weighted", labels=range(num_classes), zero_division=0)
    )

    specificity_per_class = []
    total_sum = cm.sum()
    for c in range(num_classes):
        tn = total_sum - cm[c, :].sum() - cm[:, c].sum() + cm[c, c]
        fp = cm[:, c].sum() - cm[c, c]
        specificity_per_class.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    specificity_per_class = np.array(specificity_per_class)
    specificity_macro = float(np.mean(specificity_per_class))

    try:
        roc_auc_macro = float(roc_auc_score(all_labels, all_probs, average="macro", multi_class="ovr"))
        roc_auc_weighted = float(roc_auc_score(all_labels, all_probs, average="weighted", multi_class="ovr"))
    except Exception as e:
        print(f"ROC-AUC calculation warning: {e}")
        roc_auc_macro, roc_auc_weighted = 0.0, 0.0

    print("\n" + "=" * 65)
    print(f"TEST EVALUATION METRICS — {tag}")
    print("=" * 65)
    print(f"Accuracy           : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"Recall (Macro)     : {recall_macro:.4f}")
    print(f"Recall (Weighted)  : {recall_weighted:.4f}")
    print(f"F1 Score (Macro)   : {f1_macro:.4f}")
    print(f"F1 Score (Weighted): {f1_weighted:.4f}")
    print(f"Specificity (Macro): {specificity_macro:.4f}")
    print(f"ROC-AUC (Macro)    : {roc_auc_macro:.4f}")
    print(f"ROC-AUC (Weighted) : {roc_auc_weighted:.4f}")

    # Simpan per-class metrics untuk error analysis
    per_class_df = pd.DataFrame({
        "class_id": list(range(num_classes)),
        "class_name": [
            label_names[c] if label_names and c in label_names else f"class_{c}"
            for c in range(num_classes)
        ],
        "recall": recall_per_class,
        "f1": f1_per_class,
        "specificity": specificity_per_class,
    })
    per_class_path = out_dir / f"per_class_{tag}.csv"
    per_class_df.to_csv(per_class_path, index=False)
    print("\nTop-10 Kelas dengan F1 Terendah:")
    print(per_class_df.sort_values("f1").head(10).to_string(index=False))

    report_str = classification_report(all_labels, all_preds, digits=4, zero_division=0)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 60 + "\n")
        f.write(f"TEST EVALUATION METRICS — {tag}\n")
        f.write("=" * 60 + "\n")
        f.write(f"Accuracy           : {test_acc:.4f}\n")
        f.write(f"Recall (Macro)     : {recall_macro:.4f}\n")
        f.write(f"F1 Score (Macro)   : {f1_macro:.4f}\n")
        f.write(f"Specificity (Macro): {specificity_macro:.4f}\n")
        f.write(f"ROC-AUC (Macro)    : {roc_auc_macro:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(report_str + "\n")

    # ── Plot Confusion Matrix ──────────────────────────────────────────────────
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix — {tag} (Acc = {test_acc * 100:.2f}%)")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = out_dir / f"confusion_matrix_{tag}.png"
    plt.savefig(cm_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved -> {cm_path}")

    # ── Plot Macro-Average ROC Curve ───────────────────────────────────────────
    all_fpr = np.linspace(0, 1, 200)
    mean_tpr = np.zeros_like(all_fpr)
    valid_roc = 0
    for i in range(num_classes):
        y_bin = (all_labels == i).astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            continue
        fpr_i, tpr_i, _ = roc_curve(y_bin, all_probs[:, i])
        mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
        valid_roc += 1
    if valid_roc > 0:
        mean_tpr /= valid_roc

    plt.figure(figsize=(7, 6))
    plt.plot(all_fpr, mean_tpr, lw=2.2, label=f"Macro-Avg ROC (AUC = {roc_auc_macro:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Guess")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title(f"Macro ROC Curve (OvR) — {tag}")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_path = out_dir / f"roc_curve_{tag}.png"
    plt.savefig(roc_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"ROC curve saved -> {roc_path}")

    # ── Export ONNX ────────────────────────────────────────────────────────────
    onnx_path = out_dir / f"plankton_classifier_{tag}.onnx"
    try:
        model_cpu = copy.deepcopy(model).cpu().eval()
        dummy = torch.randn(1, 1, size, size)
        export_kwargs = dict(
            input_names=["image"],
            output_names=["logits"],
            opset_version=17,
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        )
        try:
            torch.onnx.export(model_cpu, dummy, str(onnx_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)
        print(f"ONNX model saved -> {onnx_path}")
    except Exception as e:
        print(f"ONNX export warning: {e}")

    metrics = {
        "model": model_name,
        "run_tag": tag,
        "accuracy": test_acc,
        "recall_macro": recall_macro,
        "recall_weighted": recall_weighted,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "specificity_macro": specificity_macro,
        "roc_auc_macro": roc_auc_macro,
        "roc_auc_weighted": roc_auc_weighted,
        "num_classes": int(num_classes),
        "test_samples": int(len(all_labels)),
    }
    metrics_path = out_dir / f"metrics_{tag}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics JSON saved -> {metrics_path}")
    return metrics
