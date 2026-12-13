# PAPER_TO_CODE.md — Pemetaan Detail Paper & Laporan ke Kode Repositori

Dokumen ini memetakan setiap bagian metodologi, arsitektur, persamaan matematika, dan tabel hasil pada paper rujukan Hawari et al. (ICITRI 2026) serta Laporan Teknis Reimplementasi ke file dan fungsi di repositori ini.

> **Paper Rujukan:** M. F. Hawari, E. Prakasa, A. Bisri, D. R. Noerdjito, A. Rachman, and M. C. T. Manullang, *"Benchmarking Lightweight CNN Architectures for Plankton Classification on Raspberry Pi 5,"* IEEE ICITRI, 2026, pp. 1–6, doi: `10.1109/ICITRI71999.2026.11751264`.

---

## 1. Dataset, Filtering & Pra-pemrosesan (Section III-A & III-C, Gambar 1)

| Konsep Paper / Laporan | Spesifikasi | Implementasi Kode |
|---|---|---|
| Dataset Sumber | Hugging Face `nf-whoi/whoi-plankton-small` (`57.999` citra, `100` kelas) | `main.py` (`load_dataset`) & `notebooks/01–03` (Cell 6) |
| Filtering Kelas | Buang kelas dengan `< 100` citra di subset `train` → **81 kelas** | `preprocessing.py` → `load_and_filter_data()` |
| Balanced Split per Kelas | `100` train (`8.100`), `15` val (`1.215`), `25` test (`2.025`) → **11.340 citra** | `preprocessing.py` → `_collect_balanced_split()` |
| Grayscale & Resize | Konversi ke grayscale 1-channel (`"L"`), resize `64×64`, normalisasi `[0, 1]` | `preprocessing.py` → `resize_image()`, `FastTensorLoader` / `PlanktonArrayDataset` |
| Augmentasi Data (7×) | Original + Horizontal Flip + Vertical Flip + 3× Random Rotation (`0–179°`) + Zoom (`1.15–1.30×`) → **56.700 citra latih** | `preprocessing.py` → `augment_data()`, `zoom_pil()` |
| **Modifikasi Eksperimen 1–3 (*Square Padding*)** | Kanvas persegi dengan pengisi **median intensitas piksel tepi** (*border-median fill*) sebelum *resize* `64×64` (Gambar 1 Laporan) | `preprocessing.py` → `get_border_fill_value()`, `pad_to_square()`, flag CLI `--square-pad` |

---

## 2. Arsitektur Model (Section III-B, Gambar 2–4 Laporan, Tabel V)

Semua model dilatih **dari awal (*from scratch*, tanpa bobot pralatih)** dengan input `1 × 64 × 64` grayscale dan output `81` kelas.

### 2.1 Tiga Arsitektur Utama yang Dievaluasi di Laporan

| Model | Param (Laporan / Paper) | MACs (M) | Kelas di `model.py` | Struktur & Modifikasi Eksperimen |
|---|---:|---:|---|---|
| **Si-Recon** (Gambar 2) | `1.24M` / `1.23M` | `216.96` | `SiReconBlock`, `Plank_SiRecon` (`--model Si-Recon`) | 4× `ResBlock` (`1→32→64→128→256`) + 3× `MaxPool2d(2)` + `AdaptiveAvgPool2d(1)` + `Linear(256, 81)`; tambahan `nn.Dropout(p=0.3)` sebelum `Linear` khusus Exp 2–3. |
| **Si-DSC** (Gambar 3) | `0.76M` / `0.75M` | `128.16` | `SiDSCConv`, `Plank_SiDSC` (`--model Si-DSC`) | 4× `ResBlock` berbasis *Depthwise* (`3×3, groups=C`) + *Pointwise* (`1×1`), channel `1→64→128→256→512`; tambahan `nn.Dropout(p=0.3)` sebelum `Linear(512, 81)` khusus Exp 2–3. |
| **Li-Net** Termodifikasi (Gambar 4) | `2.45M` / `2.44M` | `64.14` | `HGStem`, `H2GBlock`, `C2f`, `ADown`, `LSCD_Clsf`, `Plank_li_net` (`--model linet`) | Backbone (`HGStem`, 5× `H2GBlock` berisi 6 `GhostBlock` + `ESE`, `DWConv`), Neck (`C2f` 3 bottleneck + `ADown`), Modified Head (3× `LSCD_Clsf` concat `352` → `Dropout` opsional → `Linear(352, 81)`). |

### 2.2 Arsitektur Pembanding Tambahan (Tersedia di `model.py`)
Untuk kelengkapan reproduksi penuh paper [1], `model.py` juga menyediakan 4 arsitektur baseline tambahan (dimodifikasi ke 1-channel grayscale, 81 kelas, *from scratch*):
- `YOLO26m-cls` (`--model yolo`, ekstraksi raw logits via `extract_logits()`)
- `MobileNetV3-Small` (`--model mobilenet`, `mobilenet_v3_small(weights=None)`)
- `ShuffleNetV2 x0.5` (`--model shufflenet`, `shufflenet_v2_x0_5(weights=None)`, sesuai `0.42M` params Table IV paper)
- `EfficientNet-B0` (`--model efficientnet`, `efficientnet_b0(weights=None)`)

---

## 3. Konfigurasi Pelatihan & 3 Skenario Eksperimen (Tabel I & III Laporan)

| Hyperparameter | Baseline Laporan | Exp 1 (`SquarePad`) | Exp 2 (`AdamW`) | Exp 3 (`SGD`) | Implementasi Kode |
|---|---|---|---|---|---|
| Random Seed | `13` | `13` | `13` | `13` | `preprocessing.py` → `set_seed(13)` |
| Resize | Langsung `64×64` | `SquarePad 64×64` | `SquarePad 64×64` | `SquarePad 64×64` | `main.py` (`--square-pad`) |
| Loss | `CrossEntropyLoss` | `CrossEntropyLoss` | `CE (LS=0.1)` | `CE (LS=0.1)` | `train.py` (`--label-smoothing`) |
| Optimizer | `Adam` | `Adam` | `AdamW` | `SGD+Nesterov` (`mom=0.9`) | `train.py` → `_build_optimizer()` |
| Learning Rate | `0.001` | `0.001` | `0.001` | `0.05` (`0.03` Li-Net) | `main.py` (`--lr`) |
| Weight Decay | `0.0` | `0.0` | `1e-4` | `5e-4` | `main.py` (`--weight-decay`) |
| Dropout | `0.0` | `0.0` | `0.3` | `0.3` | `model.py` (`--dropout`) |
| Batch Size | `512` *(paper: `16`)* | `512` | `512` | `512` | `main.py` (`--batch-size 512`) |
| Scheduler & Epochs | `CosineAnnealingLR`, `120` | `CosineAnnealingLR`, `120` | `CosineAnnealingLR`, `120` | `CosineAnnealingLR`, `120` | `train.py` → `train_model()` |
| Model Selection | Best `val_acc` | Best `val_acc` | Best `val_acc` | Best `val_acc` | `train.py` (`best_model_*.pt`) |

---

## 4. Evaluasi Metrik & Uji Statistik (Persamaan 1–6, Tabel II–IV Laporan)

| Persamaan / Tabel | Deskripsi | Implementasi Kode | Rekap Hasil |
|---|---|---|---|
| **Eq. (1)** Accuracy | Proporsi prediksi benar pada `2.025` citra uji | `test.py` → `evaluate_model()` (`test_acc`) | `results/summary_table2_baseline.csv`, `results/summary_table3_experiments.csv` |
| **Eq. (2)** Macro Recall | Rata-rata recall pada `C = 81` kelas | `test.py` → `recall_score(..., average="macro")` | `results/summary_table2_baseline.csv` |
| **Eq. (3)** Macro F1-Score | Rata-rata harmonic mean precision & recall (`C = 81`) | `test.py` → `f1_score(..., average="macro")` | `results/summary_table2_baseline.csv`, `results/summary_table3_experiments.csv` |
| **Eq. (4)** Macro Specificity | Rata-rata `TN_c / (TN_c + FP_c)` dari confusion matrix `81×81` | `test.py` → loop `specificity_per_class` | `results/summary_table2_baseline.csv` |
| **Eq. (5)** Macro ROC-AUC | One-vs-Rest multiclass macro ROC-AUC | `test.py` → `roc_auc_score(..., average="macro", multi_class="ovr")` | `results/summary_table2_baseline.csv`, `results/summary_table3_experiments.csv` |
| **Eq. (6) & Tabel IV** McNemar mid-P | $P_{\text{mid-P}} = 2 \cdot \text{binomcdf}(b, b+c, 0.5) - \text{binompdf}(b, b+c, 0.5)$ (`b < c`) | `mcnemar_test.py` → `compute_mcnemar_mid_p()` dari `preds_*.npz` | `results/summary_table4_mcnemar.csv` |
| **Gambar 6** Error Analysis | Confusion matrix `81×81` & identifikasi kelas tersulit (*other_interaction*, *Chaetoceros pennate*, *pennates_on_diatoms*, *Ditylum*/*Guinardia delicatula*) | `test.py` → `confusion_matrix_*.png` & `per_class_*.csv` | Diulas di Section IV-B Laporan |

---

## 5. Pengukuran Efisiensi Inferensi ONNX (Section III-D & Tabel V Laporan)

| Metrik Tabel V | Protokol Pengukuran | Implementasi Kode | Rekap Hasil |
|---|---|---|---|
| Export ONNX | Export bobot validasi terbaik ke `.onnx` (`opset_version=17`, dynamic batch) | `test.py` → `torch.onnx.export(...)` & Cell 22 Notebook | `results/summary_table5_onnx_benchmark.csv` |
| Params (M), MACs (M), Ukuran `.onnx` (MB) | Profil struktural *hardware-independent* memakai **`onnx-tool`** | `benchmark_onnx.py` → `profile_with_onnx_tool()` | `Si-Recon: 216.96M`, `Si-DSC: 128.16M`, `Li-Net: 64.14M` |
| Kecepatan Inferensi (CPU FPS & Latency) | Diukur dengan **`onnxruntime` (`CPUExecutionProvider`)** pada citra RGB acak `64–512 px` yang di-preprocess ke `64×64` grayscale `[0, 1]` | `benchmark_onnx.py` → `benchmark_ort()` & Cell 22 Notebook | `Si-DSC: 1,569.77 FPS`, `Li-Net: 400.06 FPS`, `Si-Recon: 227.36 FPS` |

---

## 6. Notebook Eksperimen (*Self-Contained* untuk Colab / Kaggle GPU)

Seluruh 12 skenario pelatihan (3 arsitektur × 4 skenario), evaluasi metrik, penyimpanan `preds_*.npz`, export ONNX, dan benchmark CPU dapat dijalankan langsung melalui 3 notebook berikut:
- `notebooks/01_Si_Recon_Reproduction_and_Experiments.ipynb`
- `notebooks/02_Si_DSC_Reproduction_and_Experiments.ipynb`
- `notebooks/03_Li_Net_Reproduction_and_Experiments.ipynb`
