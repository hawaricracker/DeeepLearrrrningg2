"""
Uji Statistik McNemar's mid-P Test (Paper Section IV-B, Eq. 6 & Table III).

Membandingkan dua model (mis. Si-Recon vs Si-DSC) pada test set yang 100% identik
dari file hasil evaluasi `preds_*.npz` (berisi y_true, y_pred).

Contoh penggunaan:
    python mcnemar_test.py --pred-a results/preds_Si-Recon.npz --pred-b results/preds_Si-DSC.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom


def compute_mcnemar_mid_p(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """
    Hitung tabel kontingensi 2x2 dan McNemar's mid-P value sesuai Eq. (6) paper:
        P_mid-P = 2 * binomcdf(b, b + c, 0.5) - binompdf(b, b + c, 0.5),  dengan b = min(n01, n10)
    """
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true

    both_correct = int(np.sum(correct_a & correct_b))
    a_correct_b_wrong = int(np.sum(correct_a & ~correct_b))
    a_wrong_b_correct = int(np.sum(~correct_a & correct_b))
    both_wrong = int(np.sum(~correct_a & ~correct_b))

    n = a_correct_b_wrong + a_wrong_b_correct
    if n == 0:
        mid_p = 1.0
        exact_p = 1.0
    elif a_correct_b_wrong == a_wrong_b_correct:
        mid_p = 1.0
        exact_p = 1.0
    else:
        b = min(a_correct_b_wrong, a_wrong_b_correct)
        cdf_val = float(binom.cdf(b, n, 0.5))
        pmf_val = float(binom.pmf(b, n, 0.5))
        exact_p = min(1.0, 2.0 * cdf_val)
        mid_p = max(0.0, min(1.0, 2.0 * cdf_val - pmf_val))

    return {
        "n_samples": int(len(y_true)),
        "acc_a": float(correct_a.mean()),
        "acc_b": float(correct_b.mean()),
        "contingency_table": {
            "both_correct": both_correct,
            "a_correct_b_incorrect": a_correct_b_wrong,
            "a_incorrect_b_correct": a_wrong_b_correct,
            "both_incorrect": both_wrong,
        },
        "discordant_n": int(n),
        "mid_p_value": round(mid_p, 6),
        "exact_p_value": round(exact_p, 6),
        "significant_alpha_0_05": bool(mid_p < 0.05),
    }


def main():
    parser = argparse.ArgumentParser(description="McNemar's mid-P Test (Table III & Eq. 6)")
    parser.add_argument("--pred-a", type=str, required=True, help="Path ke preds_ModelA.npz")
    parser.add_argument("--pred-b", type=str, required=True, help="Path ke preds_ModelB.npz")
    parser.add_argument("--name-a", type=str, default="Si-Recon", help="Label Model A")
    parser.add_argument("--name-b", type=str, default="Si-DSC", help="Label Model B")
    parser.add_argument("--out", type=str, default="", help="Path opsional simpan JSON hasil")
    args = parser.parse_args()

    data_a = np.load(args.pred_a)
    data_b = np.load(args.pred_b)

    y_true_a, y_pred_a = data_a["y_true"], data_a["y_pred"]
    y_true_b, y_pred_b = data_b["y_true"], data_b["y_pred"]

    if not np.array_equal(y_true_a, y_true_b):
        raise ValueError("y_true antara Model A dan Model B tidak identik! Pastikan urutan test set sama.")

    res = compute_mcnemar_mid_p(y_true_a, y_pred_a, y_pred_b)
    ct = res["contingency_table"]

    print("=" * 65)
    print(f"McNemar's mid-P Test: {args.name_a} vs {args.name_b}")
    print("=" * 65)
    print(f"{args.name_a} Accuracy : {res['acc_a']:.4f} ({res['acc_a'] * 100:.2f}%)")
    print(f"{args.name_b} Accuracy : {res['acc_b']:.4f} ({res['acc_b'] * 100:.2f}%)")
    print("\nContingency Table (Table III format):")
    print(f"                  | {args.name_b} Correct | {args.name_b} Incorrect")
    print("-" * 55)
    print(f"{args.name_a:17s} Correct   | {ct['both_correct']:14d} | {ct['a_correct_b_incorrect']:16d}")
    print(f"{args.name_a:17s} Incorrect | {ct['a_incorrect_b_correct']:14d} | {ct['both_incorrect']:16d}")
    print("-" * 55)
    print(f"Discordant pairs (b + c) : {res['discordant_n']}")
    print(f"McNemar mid-P value      : {res['mid_p_value']:.4f}  (Paper Table III: 0.8038)")
    print(f"McNemar exact p-value    : {res['exact_p_value']:.4f}")
    verdict = (
        "Signifikan secara statistik (p < 0.05)"
        if res["significant_alpha_0_05"]
        else "TIDAK signifikan secara statistik (p >= 0.05)"
    )
    print(f"Kesimpulan (alpha=0.05)  : {verdict}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model_a": args.name_a, "model_b": args.name_b, **res}
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nHasil disimpan -> {out_path}")


if __name__ == "__main__":
    main()
