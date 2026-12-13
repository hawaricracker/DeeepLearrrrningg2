# PAPER_TO_CODE.md — Pemetaan Detail Paper & Laporan ke Kode Repositori

Dokumen ini memetakan secara rinci (hingga **nama fungsi, kelas, dan nomor baris eksak**) setiap komponen metodologi, arsitektur, persamaan matematika, protokol eksperimen, serta tabel hasil dari paper rujukan **Hawari et al. (IEEE ICITRI 2026)** dan **Laporan Teknis Reimplementasi** ke kode sumber pada repositori ini.

> **Paper Rujukan:** M. F. Hawari, E. Prakasa, A. Bisri, D. R. Noerdjito, A. Rachman, and M. C. T. Manullang, *"Benchmarking Lightweight CNN Architectures for Plankton Classification on Raspberry Pi 5,"* IEEE ICITRI, 2026, pp. 1–6, doi: `10.1109/ICITRI71999.2026.11751264`.

---

## 1. Dataset, Filtering & Pra-pemrosesan (Paper Section III-A & III-C, Gambar 1 Laporan)

| Konsep Paper / Laporan | Spesifikasi | File & Nomor Baris | Fungsi / Kelas |
|---|---|---|---|
| Reproduksibilitas Seed | `seed = 13` (Python `random`, NumPy, PyTorch CPU & CUDA) | [`preprocessing.py`](preprocessing.py#L14-L22), [`main.py`](main.py#L99) | `set_seed(13)` |
| Dataset Sumber | Hugging Face `nf-whoi/whoi-plankton-small` (`57.999` citra, `100` kelas) | [`main.py`](main.py#L102-L103) | `load_dataset("nf-whoi/whoi-plankton-small")` |
| Filtering Kelas (`< 100` dibuang) | Kelas dengan jumlah `< 100` di split `train` disaring secara deterministik (`sorted`) → **81 kelas** | [`preprocessing.py`](preprocessing.py#L97-L132) | `load_and_filter_data()` |
| Balanced Split per Kelas | `100` train (`8.100`), `15` val (`1.215`), `25` test (`2.025`) → total **11.340 citra** | [`preprocessing.py`](preprocessing.py#L67-L94) | `_collect_balanced_split()` |
| Grayscale, Resize & Normalisasi | Konversi grayscale 1-channel (`"L"`), resize `64×64` bilinear, normalisasi `[0, 1]` (`float().div_(255.0)`) | [`preprocessing.py`](preprocessing.py#L44-L48), [`preprocessing.py`](preprocessing.py#L186-L252) | `resize_image()`, `build_eval_arrays()`, `FastTensorLoader` |
| Augmentasi Data Latih (`7×`) | Original + Horizontal Flip (`mirror`) + Vertical Flip (`flip`) + 3× Random Rotation (`0–179°`, `expand=True`) + Zoom (`1.15–1.30×`) → **`56.700` sampel latih** (disimpan `uint8` ~232 MB) | [`preprocessing.py`](preprocessing.py#L51-L64), [`preprocessing.py`](preprocessing.py#L135-L183) | `zoom_pil()`, `augment_data()` |
| **Modifikasi Exp 1–3: *Square Padding*** | Citra non-persegi (`w ≠ h`) ditempatkan di tengah kanvas persegi `max(w,h)×max(w,h)` dengan pengisi **median intensitas piksel tepi** (*border-median fill*) sebelum *resize* `64×64` (Gambar 1 Laporan) | [`preprocessing.py`](preprocessing.py#L25-L48), [`main.py`](main.py#L56-L60) | `get_border_fill_value()`, `pad_to_square()`, flag `--square-pad` |
| Batching & DataLoader | Pengacakan deterministik (`torch.Generator(seed=13)`) dan konversi ke tensor `(B, 1, 64, 64)` | [`preprocessing.py`](preprocessing.py#L202-L273) | `PlanktonArrayDataset`, `FastTensorLoader`, `create_dataloaders()` |

---

## 2. Arsitektur Model & Trace Dimensi Tensor (Paper Section III-B, Gambar 2–4 Laporan, Tabel V)

Seluruh model dilatih **dari awal (*from scratch*, tanpa bobot pralatih)** dengan input `(B, 1, 64, 64)` dan output `(B, 81)`.

### 2.1 Tiga Arsitektur Utama Laporan

| Model | Param (Laporan / Paper) | MACs (M) | File & Baris | Kelas & Factory Key | Trace Dimensi Spasial & Modifikasi Dropout |
|---|---:|---:|---|---|---|
| **Si-Recon** (Fig. 3 Paper / Gbr. 2 Laporan) | `1.24M` / `1.23M` | `216.96` | [`model.py`](model.py#L230-L261) | `SiReconBlock`, `Plank_SiRecon` (`--model Si-Recon`) | `(1,64,64)` → `ResBlock(32)+Pool` `(32,32,32)` → `ResBlock(64)+Pool` `(64,16,16)` → `ResBlock(128)+Pool` `(128,8,8)` → `ResBlock(256)` `(256,8,8)` → `GAP(1×1)` → `(256)` → `[Dropout(p)]` → `Linear(256, 81)` |
| **Si-DSC** (Fig. 4 Paper / Gbr. 3 Laporan) | `0.76M` / `0.75M` | `128.16` | [`model.py`](model.py#L263-L297) | `SiDSCConv`, `Plank_SiDSC` (`--model Si-DSC`) | Mengganti conv `3×3` standar dengan *Depthwise* (`3×3, groups=C`) + *Pointwise* (`1×1`), channel `1→64→128→256→512` dengan 3× `MaxPool2d(2)` → `GAP(1×1)` → `(512)` → `[Dropout(p)]` → `Linear(512, 81)` |
| **Li-Net Termodifikasi** (Fig. 5 Paper / Gbr. 4 Laporan) | `2.45M` / `2.44M` | `64.14` | [`model.py`](model.py#L13-L228) | `HGStem`, `GhostBlock`, `ESE`, `H2GBlock`, `C2f`, `ADown`, `LSCD_Clsf`, `Plank_li_net` (`--model linet`) | **Backbone:** `HGStem` `(32,16,16)` → `b1` `(32,8,8)` → `b2` `(32,4,4)` → `b3` `(32,2,2)`. **Neck (FPN-PAN):** `Upsample + C2f` (`64`, `96` ch) & `ADown + C2f` (`128`, `128` ch). **Modified Head:** 3× `LSCD_Clsf` (`96+128+128 = 352`) → `[Dropout(p)]` → `Linear(352, 81)` |

> **Catatan Efisiensi Modifikasi:** Lapisan `nn.Dropout(p=0.3)` pada Exp 2–3 ditempatkan tepat sebelum `nn.Linear` akhir sehingga **tidak aktif saat inferensi (`model.eval()`)** dan **menambah 0 parameter maupun 0 MACs**.

### 2.2 Arsitektur Pembanding Tambahan di `model.py`
Factory [`create_model()`](model.py#L749-L820) juga menyediakan 4 arsitektur baseline tambahan dari paper [1] (seluruhnya disesuaikan via [`_to_grayscale_conv()`](model.py#L736-L746) ke 1-channel grayscale & `weights=None`):
- `YOLO26m-cls` (`--model yolo`, ekstraksi raw logits melalui [`extract_logits()`](model.py#L713-L733))
- `MobileNetV3-Small` (`--model mobilenet`, `mobilenet_v3_small(weights=None)`)
- `ShuffleNetV2 x0.5` (`--model shufflenet`, `shufflenet_v2_x0_5(weights=None)`, cocok `0.42M` params Table IV paper)
- `EfficientNet-B0` (`--model efficientnet`, `efficientnet_b0(weights=None)`)

---

## 3. Konfigurasi Pelatihan & 3 Skenario Eksperimen (Paper Table I, Laporan Tabel I & III)

| Hyperparameter | Baseline Laporan | Exp 1 (`SquarePad`) | Exp 2 (`AdamW`) | Exp 3 (`SGD`) | File & Baris |
|---|---|---|---|---|---|
| Random Seed | `13` | `13` | `13` | `13` | [`main.py`](main.py#L40), [`preprocessing.py`](preprocessing.py#L14-L22) |
| Metode Resize | Langsung `64×64` | `SquarePad 64×64` | `SquarePad 64×64` | `SquarePad 64×64` | [`main.py`](main.py#L56-L60), [`preprocessing.py`](preprocessing.py#L25-L48) |
| Loss Function | `CrossEntropyLoss` | `CrossEntropyLoss` | `CE (LS=0.1)` | `CE (LS=0.1)` | [`train.py`](train.py#L92-L96) (`--label-smoothing`) |
| Optimizer | `Adam` | `Adam` | `AdamW` | `SGD+Nesterov (mom=0.9)` | [`train.py`](train.py#L40-L54) (`_build_optimizer()`) |
| Learning Rate | `0.001` | `0.001` | `0.001` | `0.05` (`0.03` Li-Net) | [`main.py`](main.py#L39) (`--lr`) |
| Weight Decay | `0.0` | `0.0` | `1e-4` | `5e-4` | [`main.py`](main.py#L51) (`--weight-decay`) |
| Dropout Head | `0.0` | `0.0` | `0.3` | `0.3` | [`main.py`](main.py#L55), [`model.py`](model.py#L192-L297) |
| Batch Size | `512` *(paper: `16`)* | `512` | `512` | `512` | [`main.py`](main.py#L38) (`--batch-size`) |
| Scheduler & Epochs | `CosineAnnealingLR`, `120` | `CosineAnnealingLR`, `120` | `CosineAnnealingLR`, `120` | `CosineAnnealingLR`, `120` | [`train.py`](train.py#L99), [`train.py`](train.py#L137-L229) |
| Best Checkpointing | Simpan `best_model_*.pt` saat `val_acc > best_val_acc` | Sama | Sama | Sama | [`train.py`](train.py#L192-L197) |
| Plot Kurva Latih | Loss & Accuracy Train vs Val | Sama | Sama | Sama | [`train.py`](train.py#L232-L257) (`plot_training_curves()`) |

---

## 4. Evaluasi Metrik & Uji Statistik (Persamaan 1–6, Tabel II–IV & Gambar 6 Laporan)

| Persamaan / Tabel | Formula / Deskripsi | File & Baris | Rekap CSV di Repo |
|---|---|---|---|
| **Eq. (1)** Accuracy | $\text{Acc} = \frac{TP+TN}{TP+TN+FP+FN}$ pada `2.025` citra uji | [`test.py`](test.py#L75) | [`summary_table2_baseline.csv`](results/summary_table2_baseline.csv), [`summary_table3_experiments.csv`](results/summary_table3_experiments.csv) |
| **Eq. (2)** Macro Recall | $\frac{1}{C}\sum_{c=1}^{C} \frac{TP_c}{TP_c+FN_c}$ (`C = 81`) | [`test.py`](test.py#L78-L85) (`recall_score(..., average="macro")`) | [`summary_table2_baseline.csv`](results/summary_table2_baseline.csv) |
| **Eq. (3)** Macro F1-Score | $\frac{1}{C}\sum_{c=1}^{C} \frac{2 \cdot \text{Rec}_c \cdot \text{Prec}_c}{\text{Rec}_c + \text{Prec}_c}$ | [`test.py`](test.py#L88-L95) (`f1_score(..., average="macro")`) | [`summary_table2_baseline.csv`](results/summary_table2_baseline.csv), [`summary_table3_experiments.csv`](results/summary_table3_experiments.csv) |
| **Eq. (4)** Macro Specificity | $\frac{1}{C}\sum_{c=1}^{C} \frac{TN_c}{TN_c+FP_c}$ dari confusion matrix `81×81` | [`test.py`](test.py#L98-L105) (`specificity_per_class`) | [`summary_table2_baseline.csv`](results/summary_table2_baseline.csv) |
| **Eq. (5)** Macro ROC-AUC | One-vs-Rest multiclass macro ROC-AUC | [`test.py`](test.py#L107-L112) (`roc_auc_score(..., multi_class="ovr")`) | [`summary_table2_baseline.csv`](results/summary_table2_baseline.csv), [`summary_table3_experiments.csv`](results/summary_table3_experiments.csv) |
| **Eq. (6) & Tabel IV** McNemar mid-P | $P_{\text{mid-P}} = 2 \cdot \text{binomcdf}(b, b+c, 0.5) - \text{binompdf}(b, b+c, 0.5),\ b < c$ | [`mcnemar_test.py`](mcnemar_test.py#L19-L60) (`compute_mcnemar_mid_p()` membaca `preds_*.npz`) | [`summary_table4_mcnemar.csv`](results/summary_table4_mcnemar.csv) |
| **Gambar 6** Error Analysis | Confusion matrix `81×81` + rekap per-kelas (`other_interaction`, `Chaetoceros_pennate`, `pennates_on_diatoms`, `Ditylum`/`Guinardia_delicatula`) | [`test.py`](test.py#L127-L166) (`per_class_*.csv`, `confusion_matrix_*.png`) | Diulas pada Section IV-B Laporan |

---

## 5. Pengukuran Efisiensi Inferensi ONNX (Paper Section III-D & Tabel V Laporan)

| Metrik Tabel V | Protokol Pengukuran | File & Baris | Rekap Hasil |
|---|---|---|---|
| Export ONNX | Export checkpoint validasi terbaik ke `.onnx` (`opset_version=17`, dynamic batch axis) | [`test.py`](test.py#L198-L216) | `Si-Recon: 4.72 MB`, `Si-DSC: 2.87 MB`, `Li-Net: 9.46 MB` |
| Params (M) & MACs (M) | Profil struktural *hardware-independent* memakai **`onnx-tool`** (`shape_infer` + `profile`) | [`benchmark_onnx.py`](benchmark_onnx.py#L31-L72) (`profile_with_onnx_tool()`) | `Si-Recon: 216.96M`, `Si-DSC: 128.16M`, `Li-Net: 64.14M` (identik dengan Paper!) |
| Kecepatan Inferensi (FPS & Latency) | Diukur dengan **`onnxruntime` (`CPUExecutionProvider`)** pada citra RGB acak `64–512 px` yang di-preprocess ke `64×64` grayscale `[0, 1]` | [`benchmark_onnx.py`](benchmark_onnx.py#L75-L134) (`benchmark_ort()`) | `Si-DSC: 1.569,77 FPS`, `Li-Net: 400,06 FPS`, `Si-Recon: 227,36 FPS` ([`summary_table5_onnx_benchmark.csv`](results/summary_table5_onnx_benchmark.csv)) |

---

## 6. Peta Cepat 6 Lingkup Tanya Jawab Presentasi (Slide 8 Tugas Besar)

Panduan cepat bagi seluruh anggota untuk menjelaskan bagian kode mana pun saat sesi tanya jawab:

1. **Pra-pemrosesan data hingga siap dilatih:** [`preprocessing.py`](preprocessing.py#L14-L273) (`load_and_filter_data` → `augment_data` → `build_eval_arrays` → `FastTensorLoader`, menghasilkan tensor `(B, 1, 64, 64)` rentang `[0, 1]`).
2. **Definisi model dan fungsi pendukungnya:** [`model.py`](model.py#L13-L297) (`Plank_li_net`, `Plank_SiRecon`, `Plank_SiDSC`) dan factory [`create_model()`](model.py#L749-L820).
3. **Pelatihan model dan skema validasi:** [`train.py`](train.py#L40-L229) (`_build_optimizer`, `CosineAnnealingLR`, evaluasi tiap epoch pada `1.215` citra val, simpan bobot terbaik hanya saat `val_acc > best_val_acc`).
4. **Pengujian terhadap model terlatih:** [`test.py`](test.py#L24-L235) (`evaluate_model` pada `2.025` citra uji, simpan `preds_*.npz`, `per_class_*.csv`, confusion matrix, ROC curve, & export ONNX) + [`mcnemar_test.py`](mcnemar_test.py#L19-L60) + [`benchmark_onnx.py`](benchmark_onnx.py#L31-L134).
5. **Modifikasi untuk percobaan peningkatan kinerja:**
   - **Exp 1:** `--square-pad` ([`pad_to_square()`](preprocessing.py#L32-L41) dengan `get_border_fill_value()`).
   - **Exp 2:** `--square-pad --optimizer adamw --weight-decay 1e-4 --label-smoothing 0.1 --dropout 0.3`.
   - **Exp 3:** `--square-pad --optimizer sgd --lr 0.05 (0.03 Li-Net) --momentum 0.9 --weight-decay 5e-4 --label-smoothing 0.1 --dropout 0.3`.
6. **Protokol pengujian agar hasil sebanding dengan paper:** Split `81 kelas` (`100/15/25 = 11.340` citra) dan `seed=13` dijaga identik, metrik dihitung dengan Eq. (1)–(6) yang sama, dan perbedaan terkontrol dicatat eksplisit di Bagian 7 di bawah.

---

## 7. Catatan Perbedaan Terkontrol (Paper vs Reimplementasi) & Reproducibility

| Aspek | Paper Rujukan [1] | Reimplementasi Laporan | Justifikasi & Dampak Terukur |
|---|---|---|---|
| **Batch Size** | `16` (`3.544` iterasi/epoch pada `56.700` citra teraugmentasi; setara `506` iterasi pada `8.100` citra dasar) | `512` (`111` iterasi/epoch pada `56.700` citra teraugmentasi; setara `16` iterasi pada `8.100` citra dasar) | Memangkas durasi pelatihan menjadi `14,3–20,8` menit/skenario. Pada baseline `Adam`, frekuensi pembaruan bobot yang lebih sedikit membuat `Si-Recon` tetap mencapai `98,95%` paper, sementara `Si-DSC` (`92,51%`) dan `Li-Net` (`94,43%`) sedikit lebih rendah sebelum dipulihkan oleh **Exp 3 (`SGD+Nesterov`)** menjadi `93,75%` (`Si-DSC`) dan **`99,53%`** (`Li-Net`). |
| **Perangkat Benchmark Inferensi** | Raspberry Pi 5 (`10.000` run, CPU + Watt via `vcgencmd`) | CPU via `onnxruntime` + `onnx-tool` | Tidak memiliki perangkat Raspberry Pi 5; metrik *hardware-independent* (`Params` & `MACs`) terbukti identik dengan paper, dan peringkat kecepatan relatif CPU (`Si-DSC > Li-Net > Si-Recon`) konsisten dengan Raspberry Pi 5. |

### Perintah CLI Reproduksi Cepat (Sinkron dengan Laporan IEEE)
```bash
# Contoh Baseline & Exp 3 untuk 3 Model Utama (Batch 512, 120 Epoch, Seed 13)
python main.py --model Si-Recon --epoch 120 --size 64 --batch-size 512 --lr 1e-3 --run-name baseline
python main.py --model Si-DSC   --epoch 120 --size 64 --batch-size 512 --lr 1e-3 --run-name baseline
python main.py --model linet    --epoch 120 --size 64 --batch-size 512 --lr 1e-3 --run-name baseline

python main.py --model Si-DSC   --epoch 120 --size 64 --batch-size 512 --square-pad --optimizer sgd --lr 0.05 --weight-decay 5e-4 --label-smoothing 0.1 --dropout 0.3 --eta-min 1e-5 --run-name exp3_sgd
python main.py --model linet    --epoch 120 --size 64 --batch-size 512 --square-pad --optimizer sgd --lr 0.03 --weight-decay 5e-4 --label-smoothing 0.1 --dropout 0.3 --eta-min 1e-5 --run-name exp3_sgd

# Uji Statistik McNemar (Tabel IV) & Benchmark ONNX (Tabel V)
python mcnemar_test.py --pred-a results/preds_Si-Recon_baseline.npz --pred-b results/preds_Si-DSC_baseline.npz
python benchmark_onnx.py --onnx-dir results/ --runs 1000
```

### Notebook Eksperimen (*Self-Contained* untuk Colab / Kaggle GPU)
- [`notebooks/01_Si_Recon_Reproduction_and_Experiments.ipynb`](notebooks/01_Si_Recon_Reproduction_and_Experiments.ipynb)
- [`notebooks/02_Si_DSC_Reproduction_and_Experiments.ipynb`](notebooks/02_Si_DSC_Reproduction_and_Experiments.ipynb)
- [`notebooks/03_Li_Net_Reproduction_and_Experiments.ipynb`](notebooks/03_Li_Net_Reproduction_and_Experiments.ipynb)
