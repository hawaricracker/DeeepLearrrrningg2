# PAPER_TO_CODE.md — Pemetaan Detail Paper ke Kode Repositori

Dokumen ini memetakan setiap bagian metodologi, arsitektur, persamaan matematika, dan tabel hasil pada paper rujukan ke file, fungsi, dan baris kode di repositori ini.

> **Paper Rujukan:** M. F. Hawari, E. Prakasa, A. Bisri, D. R. Noerdjito, A. Rachman, and M. C. T. Manullang, *"Benchmarking Lightweight CNN Architectures for Plankton Classification on Raspberry Pi 5,"* IEEE ICITRI, 2026, pp. 1–6, doi: `10.1109/ICITRI71999.2026.11751264`.

---

## 1. Dataset, Filtering & Preprocessing (Section III-A & III-C, Fig. 1–2)

| Konsep Paper | Spesifikasi di Paper | Implementasi Kode |
|---|---|---|
| Dataset Sumber | Hugging Face `nf-whoi/whoi-plankton-small` (57.999 gambar, 100 kelas) | `main.py` (`load_dataset`) & `notebooks/01–03` (Cell 6) |
| Filtering Kelas | Buang kelas dengan `< 100` gambar di subset `train` → **81 kelas** | `preprocessing.py` → `load_and_filter_data()` |
| Balanced Split per Kelas | `100` train (8.100), `15` val (1.215), `25` test (2.025) → **11.340 gambar** | `preprocessing.py` → `_collect_balanced_split()` |
| Grayscale & Resize | Konversi ke grayscale 1-channel (`"L"`), resize `64×64`, normalisasi `[0, 1]` | `preprocessing.py` → `resize_image()`, `PlanktonArrayDataset.__getitem__()` |
| Augmentasi Data (7×) | Original + Horizontal Flip + Vertical Flip + 3× Random Rotation (`0–179°`) + Zoom (`1.15–1.30×`) | `preprocessing.py` → `augment_data()`, `zoom_pil()` |
| **Modifikasi Eksperimen 1 (Square Pad)** | Padding persegi (*border-median fill*) sebelum resize `64×64` agar morfologi plankton memanjang tidak terdistorsi | `preprocessing.py` → `get_border_fill_value()`, `pad_to_square()`, flag CLI `--square-pad` |

---

## 2. Arsitektur 7 Model (Section III-B, Fig. 3–5, Table IV)

Semua model dilatih **dari awal (*from scratch*, tanpa pretrained weights)** dengan input `1 × 64 × 64` grayscale dan output `81` kelas.

| Model Paper | Parameter Paper (Table IV) | Kelas / Factory di `model.py` | Catatan Implementasi |
|---|---|---|---|
| **Si-Recon** (Fig. 3) | 1.23 M | `SiReconBlock`, `Plank_SiRecon` (`--model Si-Recon`) | 4× ResBlock (`1→32→64→128→256`) + 3× MaxPool2d + AdaptiveAvgPool2d + Linear; opsi `--dropout` untuk Exp-2/3. |
| **Si-DSC** (Fig. 4) | 0.75 M | `SiDSCConv`, `Plank_SiDSC` (`--model Si-DSC`) | Mengganti Conv 3×3 standar pada ResBlock dengan Depthwise (`groups=C`) + Pointwise (`1×1`), channel `1→64→128→256→512`. |
| **Li-Net** (Fig. 5) | 2.44 M | `HGStem`, `H2GBlock`, `C2f`, `ADown`, `LSCD_Clsf`, `Plank_li_net` (`--model linet`) | Backbone (HGStem + 5× H2GBlock @ 6 GhostBlock + ESE), Neck (C2f 3 bottleneck + ADown), Modified Head (3× LSCD-Clsf concat → 352 → Linear 81). |
| **YOLO26m-cls** | 10.44 M | `create_model("yolo", ...)` | Muat arsitektur `yolo26m-cls`, ubah conv pertama ke `in_channels=1` & head ke `81`, reset semua parameter (`reset_parameters()`), ekstraksi raw logits via `extract_logits()`. |
| **MobileNetV3** | 1.59 M | `create_model("mobilenet", ...)` | `torchvision.models.mobilenet_v3_small(weights=None)`, conv pertama `in_channels=1`, classifier akhir `num_classes=81`. |
| **ShuffleNetV2** | 0.42 M | `create_model("shufflenet", ...)` | `torchvision.models.shufflenet_v2_x0_5(weights=None)` (sesuai 0.42M params & 3.07M MACs Table IV), `conv1[0]` → 1 channel, `fc` → 81 kelas. |
| **EfficientNetB0** | 4.08 M | `create_model("efficientnet", ...)` | `torchvision.models.efficientnet_b0(weights=None)`, `features[0][0]` → 1 channel, `classifier[1]` → 81 kelas. |

---

## 3. Konfigurasi Training & Eksperimen Tambahan (Table I & Section III-C)

| Hyperparameter / Fitur | Baseline Paper (Table I) | Implementasi Kode | Flag CLI / Variasi Eksperimen |
|---|---|---|---|
| Random Seed | `13` | `preprocessing.py` → `set_seed(13)` | `--seed 13` |
| Loss Function | `CrossEntropyLoss` | `train.py` → `nn.CrossEntropyLoss` | `--loss ce` (default), `--label-smoothing 0.1` (Exp-2/3), `--loss focal` |
| Optimizer | `Adam` (`lr=0.001`) | `train.py` → `_build_optimizer()` | `--optimizer adam` (default), `adamw` (`--weight-decay 1e-4`), `sgd` (Nesterov) |
| Batch Size | `16` | `preprocessing.py` → `create_dataloaders()` | `--batch-size 16` |
| LR Scheduler | `CosineAnnealingLR` | `train.py` → `optim.lr_scheduler.CosineAnnealingLR` | `--eta-min 0.0` |
| Epochs | `120` | `train.py` → `train_model()` | `--epoch 120` |
| Model Selection | Best checkpoint berdasarkan **validation accuracy tertinggi** | `train.py` (`if val_acc > best_val_acc`) | Disimpan otomatis ke `best_model_{tag}.pt` |

---

## 4. Evaluasi Metrik & Uji Statistik (Eq. 1–6, Table II & Table III)

| Persamaan / Tabel Paper | Deskripsi | Implementasi Kode |
|---|---|---|
| **Eq. (1)** Accuracy | Proporsi prediksi benar pada test set (2.025 gambar) | `test.py` → `evaluate_model()` (`test_acc`) |
| **Eq. (2)** Macro Recall | Rata-rata recall per kelas (C = 81) | `test.py` → `recall_score(..., average="macro")` |
| **Eq. (3)** Macro F1-Score | Rata-rata harmonic mean precision & recall per kelas | `test.py` → `f1_score(..., average="macro")` |
| **Eq. (4)** Macro Specificity | Rata-rata `TN_c / (TN_c + FP_c)` dari confusion matrix 81×81 | `test.py` → loop `specificity_per_class` |
| **Eq. (5)** Macro ROC-AUC | One-vs-Rest multiclass macro ROC-AUC | `test.py` → `roc_auc_score(..., average="macro", multi_class="ovr")` |
| **Eq. (6) & Table III** McNemar's mid-P | Uji signifikansi perbedaan prediksi `Si-Recon` vs `Si-DSC` ($P_{\text{mid-P}} = 2 \cdot \text{binomcdf}(b, b+c, 0.5) - \text{binompdf}(b, b+c, 0.5)$) | `mcnemar_test.py` → `compute_mcnemar_mid_p()` menggunakan `preds_*.npz` dari `test.py` / notebooks |
| **Fig. 6–8** Error Analysis | Confusion matrix & identifikasi kelas sulit (*pennates_on_diatoms*, *other_interaction*, *diatom_flagellate*) | `test.py` → `confusion_matrix_*.png` & `per_class_*.csv` (Top-10 F1 terendah) |

---

## 5. Inference Benchmarking ONNX (Section III-D & Table IV)

| Metrik Table IV | Protokol Paper | Implementasi Kode |
|---|---|---|
| Export ONNX | Export bobot terbaik ke format `.onnx` | `test.py` → `torch.onnx.export(..., opset_version=17)` |
| Params (M), MACs (M), Memory (MB) | Diukur *hardware-independent* dari file `.onnx` memakai **`onnx-tool`** | `benchmark_onnx.py` → `profile_with_onnx_tool()` |
| Inference Speed (FPS) & CPU Usage | Diukur dengan **`onnxruntime`** pada gambar RGB acak `64–512 px` yang di-preprocess ke `64×64` grayscale + sampling CPU via **`psutil`** | `benchmark_onnx.py` → `benchmark_ort()` |

---

## 6. Notebook Siap Jalan (Google Colab / Kaggle GPU)

Untuk mempermudah eksekusi paralel di GPU cloud (Colab/Kaggle), seluruh pipeline reproduksi + 3 eksperimen peningkatan kinerja + ONNX benchmark tersedia juga dalam bentuk notebook *self-contained*:
- `notebooks/01_Si_Recon_Reproduction_and_Experiments.ipynb`
- `notebooks/02_Si_DSC_Reproduction_and_Experiments.ipynb`
- `notebooks/03_Li_Net_Reproduction_and_Experiments.ipynb`
