# Reimplementasi dan Evaluasi CNN Ringan untuk Klasifikasi Plankton pada WHOI-Plankton

Repositori ini berisi implementasi ulang (reproduksi), tiga skenario eksperimen peningkatan kinerja, uji signifikansi statistik McNemar, dan pengukuran efisiensi inferensi ONNX untuk **Tugas Besar Pembelajaran Mendalam (Deep Learning)** — Program Studi Teknik Informatika, Fakultas Teknologi Industri, Institut Teknologi Sumatera (ITERA), Semester Ganjil 2026.

> **Paper Rujukan:** M. F. Hawari, E. Prakasa, A. Bisri, D. R. Noerdjito, A. Rachman, and M. C. T. Manullang, **"Benchmarking Lightweight CNN Architectures for Plankton Classification on Raspberry Pi 5,"** *2026 International Conference on Information Technology Research and Innovation (ICITRI)*, 2026, pp. 1–6, doi: `10.1109/ICITRI71999.2026.11751264`.

---

## Tautan Luaran Proyek

- **Repositori GitHub:** https://github.com/hawaricracker/DeeepLearrrrningg2
- **Laporan Teknis IEEE (PDF):** [`docs/Laporan-Tubes-DL-RA-Kelompok-5.pdf`](docs/Laporan-Tubes-DL-RA-Kelompok-5.pdf)
- **Slide Presentasi (PDF):** [`docs/Slide-DL-RA-Kelompok-5.pdf`](docs/Slide-DL-RA-Kelompok-5.pdf)
- **Pemetaan Paper ke Kode:** [`PAPER_TO_CODE.md`](PAPER_TO_CODE.md)
- **Video Penjelasan YouTube (≤ 15 menit):** https://youtu.be/ioNOpdCxaTk

---

## 1. Anggota Kelompok

| Anggota | Nama | NIM | Email | GitHub | Fokus Kontribusi |
|---|---|---|---|---|---|
| **Anggota 1** | Muhammad Royhan Al-Fitra | `123140146` | `muhammad.123140146@student.itera.ac.id` | — | Data Pipeline (81 kelas), Reproduksi & Eksperimen `Si-Recon`, Uji McNemar |
| **Anggota 2** | M. Fadhil Hawari | `123140147` | `mfadhil.123140147@student.itera.ac.id` | `@hawaricracker` | Base Code, Arsitektur Model (`model.py`), Reproduksi & Eksperimen `Si-DSC` |
| **Anggota 3** | Muhammad Rafly Yahya R | `123140148` | `muhammad.123140148@student.itera.ac.id` | `@Flywzen` | Reproduksi & Eksperimen `Li-Net`, Benchmark ONNX, Integrasi Kode & Laporan IEEE |

> **Catatan Q&A Presentasi:** Seluruh anggota memahami dan siap menjelaskan keseluruhan 6 lingkup kode (preprocessing, arsitektur, training/validasi, pengujian, modifikasi peningkatan, dan protokol perbandingan).

---

## 2. Protokol Dataset, Pelatihan, & Eksperimen (Tabel I Laporan)

### 2.1 Dataset & Pra-pemrosesan
- **Dataset:** [`nf-whoi/whoi-plankton-small`](https://huggingface.co/datasets/nf-whoi/whoi-plankton-small) (`57.999` citra, `100` kelas).
- **Filtering Kelas:** Kelas dengan `< 100` citra pada himpunan latih disaring → tersisa **81 kelas**.
- **Split Seimbang per Kelas (Total `11.340` citra):**
  - Train: `100` citra/kelas → **8.100 citra** (menjadi **56.700 citra** setelah augmentasi 7×)
  - Validation: `15` citra/kelas → **1.215 citra**
  - Test: `25` citra/kelas → **2.025 citra**
- **Pra-pemrosesan & Augmentasi (7×):** Grayscale 1-channel, ukuran **`64 × 64`**, normalisasi piksel **`[0, 1]`**, serta augmentasi latih: *original*, *horizontal flip*, *vertical flip*, **3× random rotation** (`0–179°`), dan *zoom* (`1.15–1.30×`).
- **Modifikasi Pra-pemrosesan (Eksperimen 1–3):** *Square Padding* (*border-median fill* — menggunakan median intensitas piksel tepi agar menyatu dengan latar mikroskop) sebelum *resize* ke `64 × 64`.

### 2.2 Konfigurasi Hyperparameter (Batch Size 512, 120 Epoch, Seed 13)
Karena keterbatasan waktu pelatihan (`14,3` menit untuk `Si-Recon`, `18,5` menit untuk `Si-DSC`, dan `20,8` menit untuk `Li-Net` per skenario), `batch_size` disesuaikan dari `16` pada paper rujukan menjadi **`512`**, sementara hyperparameter lain tetap seragam (`seed=13`, `epochs=120`, `CosineAnnealingLR`, penyimpanan *best checkpoint* berdasarkan akurasi validasi puncak).

| Skenario | Ubah Ukuran | Pengoptimal | Laju Belajar | Dropout | Label Smoothing | Weight Decay |
|---|---|---|---:|---:|---:|---:|
| **Baseline** | Langsung `64×64` | `Adam` | `0.001` | `0.0` | `0.0` | `0.0` |
| **Exp 1** (`exp1_square_pad`) | `SquarePad 64×64` | `Adam` | `0.001` | `0.0` | `0.0` | `0.0` |
| **Exp 2** (`exp2_pad_ls_drop_adamw`) | `SquarePad 64×64` | `AdamW` | `0.001` | `0.3` | `0.1` | `1e-4` |
| **Exp 3** (`exp3_pad_ls_drop_sgd`) | `SquarePad 64×64` | `SGD + Nesterov` (`mom=0.9`) | `0.05` (`0.03`* Li-Net) | `0.3` | `0.1` | `5e-4` |

> **Keunggulan 3 Skenario Eksperimen:** Tidak menambah jumlah parameter maupun operasi MACs saat inferensi (`Dropout` dan *label smoothing* hanya aktif saat pelatihan).

---

## 3. Ringkasan Hasil Evaluasi (Sesuai Laporan IEEE)

Ruang lingkup evaluasi utama laporan mencakup **3 arsitektur inti** dari Hawari et al. [1]: **`Si-Recon`**, **`Si-DSC`**, dan **`Li-Net`** termodifikasi (total 12 model terlatih: 3 arsitektur × 4 skenario). Seluruh rekap tabel juga tersedia dalam format CSV di folder [`results/`](results/).

### 3.1 Perbandingan Hasil Pengujian Baseline Terhadap Paper (Tabel II Laporan)
Ambang keberhasilan reproduksi ditetapkan minimal **≥ 95%** dari angka paper (`≥ 75,95%` untuk `Si-Recon`, `≥ 75,76%` untuk `Si-DSC`, dan `≥ 69,06%` untuk `Li-Net`).

| Model | Sumber | Accuracy | Macro Recall | Macro F1 | Macro Specificity | Macro ROC-AUC | Capaian vs Paper | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Si-Recon** | Paper [1] | 0.7995 | 0.7995 | 0.7987 | 0.9975 | 0.9930 | 100.00% | Referensi |
| **Si-Recon** | **Reproduksi (Batch 512)** | **0.7911** | **0.7911** | **0.7898** | **0.9974** | **0.9922** | **98.95%** | ✅ Tercapai (≥ 95%) |
| **Si-DSC** | Paper [1] | 0.7975 | 0.7975 | 0.7940 | 0.9975 | 0.9921 | 100.00% | Referensi |
| **Si-DSC** | **Reproduksi (Batch 512)** | 0.7378 | 0.7378 | 0.7373 | 0.9967 | 0.9901 | 92.51% | 🟡 Mendekati (`93.75%` di Exp 3) |
| **Li-Net** | Paper [1] | 0.7269 | 0.7269 | 0.7284 | 0.9966 | 0.9889 | 100.00% | Referensi |
| **Li-Net** | **Reproduksi (Batch 512)** | 0.6864 | 0.6864 | 0.6859 | 0.9961 | 0.9836 | 94.43% | ✅ Tercapai di Exp 3 (`99.53%`) |

### 3.2 Perbandingan Kinerja Baseline & 3 Eksperimen Tambahan (Tabel III Laporan)

| Model | Skenario | Best Val Epoch | Test Acc | Macro F1 | Macro ROC-AUC | Selisih vs Baseline | Capaian vs Paper |
|---|---|---:|---:|---:|---:|---:|---:|
| **Si-Recon** | **Baseline** | 44 | **79.11%** | **0.7898** | **0.9922** | `0.00%` | **98.95%** |
| Si-Recon | Exp 1 (`SquarePad`) | 35 | 76.44% | 0.7598 | 0.9906 | `-2.67%` | 95.61% |
| Si-Recon | Exp 2 (`AdamW + LS + Drop`) | 64 | 77.23% | 0.7679 | 0.9835 | `-1.88%` | 96.60% |
| Si-Recon | Exp 3 (`SGD + LS + Drop`) | 101 | 77.58% | 0.7742 | 0.9850 | `-1.53%` | 97.04% |
| Si-DSC | Baseline | 47 | 73.78% | 0.7373 | 0.9901 | `0.00%` | 92.51% |
| Si-DSC | Exp 1 (`SquarePad`) | 59 | 70.62% | 0.7030 | 0.9858 | `-3.16%` | 88.55% |
| Si-DSC | Exp 2 (`AdamW + LS + Drop`) | 73 | 69.04% | 0.6843 | 0.9703 | `-4.74%` | 86.57% |
| **Si-DSC** | **Exp 3 (`SGD + LS + Drop`)** | 111 | **74.77%** | **0.7446** | **0.9791** | **`+0.99%`** | **93.75%** |
| Li-Net | Baseline | 91 | 68.64% | 0.6859 | 0.9836 | `0.00%` | 94.43% |
| Li-Net | Exp 1 (`SquarePad`) | 63 | 68.54% | 0.6837 | 0.9804 | `-0.10%` | 94.29% |
| Li-Net | Exp 2 (`AdamW + LS + Drop`) | 109 | 67.95% | 0.6772 | 0.9577 | `-0.69%` | 93.48% |
| **Li-Net** | **Exp 3 (`SGD + LS + Drop`)** | 117 | **72.35%** | **0.7226** | **0.9717** | **`+3.70%`** | **99.53%** |

### 3.3 Uji Statistik McNemar mid-P (`Si-Recon` vs `Si-DSC`, 2.025 Uji — Tabel IV Laporan)

| Kategori (2.025 Citra Uji) | Paper [1] (`batch 16`) | Baseline (`batch 512`) | Terbaik (`Si-Recon Base` vs `Si-DSC Exp 3`) |
|---|---:|---:|---:|
| Keduanya Benar | 1.488 | 1.391 | 1.383 |
| Hanya `Si-Recon` Benar | 131 | 211 | 219 |
| Hanya `Si-DSC` Benar | 127 | 103 | 131 |
| Keduanya Salah | 279 | 320 | 292 |
| **Nilai *p* (McNemar mid-P)** | `0.8038` | **`< 0.0001`** (`7.96 × 10⁻¹⁰`) | **`< 0.0001`** (`2.35 × 10⁻⁶`) |

> Selain itu, `Si-Recon` Baseline dan `Si-DSC` Exp 3 sama-sama mengungguli `Li-Net` Exp 3 secara signifikan (`p = 5.18 × 10⁻¹²` dan `p = 0.0114`).

### 3.4 Kompleksitas Struktural & Kecepatan Inferensi ONNX Runtime CPU (Tabel V Laporan)

| Model | Param (M) | Param Paper [1] | MACs (M) | Ukuran `.onnx` | ONNXRuntime CPU FPS | Latency CPU | RPi 5 FPS Paper [1] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Si-Recon** | 1.24 | 1.23 | 216.96 | 4.72 MB | 227.36 FPS | 4.40 ms | 169 FPS |
| **Si-DSC** | **0.76** | **0.75** | 128.16 | **2.87 MB** | **1,569.77 FPS** | **0.64 ms** | **214 FPS** |
| **Li-Net** | 2.45 | 2.44 | **64.14** | 9.46 MB | 400.06 FPS | 2.50 ms | 177 FPS |

> Seluruh arsitektur menyamai operasi **MACs** pada paper [1] secara persis (`216.96M`, `128.16M`, `64.14M`) dengan selisih parameter `≤ 0.01M` (efek *BatchNorm folding* pada ONNX), memvalidasi kesetiaan rekonstruksi model.

---

## 4. Audit & Perbaikan Kode dari *Base Code* Awal

| No | File | Gap / Bug Awal | Perbaikan yang Diterapkan | Status |
|---|---|---|---|---|
| 1 | `preprocessing.py`, `main.py` | `maks_sampel = 55000`, `prohibited_label = []` (100 kelas imbalanced, bukan 81 kelas `100/15/25`). | Filter `count(train) >= 100` (81 kelas), split deterministik `100/15/25` (`11.340` citra), `FastTensorLoader`, serta opsi `--square-pad`. | ✅ |
| 2 | `main.py`, `train.py` | Memakai `Focal_Loss` + `LR = 5e-3` alih-alih `CrossEntropyLoss` + `LR = 1e-3`. | Default diubah ke `CrossEntropyLoss` + `Adam (lr=1e-3)` + `CosineAnnealingLR` + auto-checkpoint `--resume` + flag CLI untuk Exp 1–3. | ✅ |
| 3 | `model.py` | Belum ada `Dropout` eksperimen; `mobilenet` & `yolo` bug (`bias`, `.to(device)`, logits); `shufflenet` & `efficientnet` belum ada. | Tambah parameter `dropout` di `Si-Recon`/`Si-DSC`/`Li-Net`, perbaiki `mobilenet` & `yolo` (`extract_logits`), serta tambahkan `shufflenet_v2_x0_5` & `efficientnet_b0` sebagai pelengkap kode. | ✅ |
| 4 | `test.py` | Belum menyimpan prediksi mentah (`preds_*.npz`), ROC 81 kelas bertumpuk legend, ONNX `opset 18`. | Simpan `preds_*.npz`, `per_class_*.csv`, `metrics_*.json`, Macro-Avg ROC curve, dan export ONNX `opset 17`. | ✅ |
| 5 | `mcnemar_test.py`, `benchmark_onnx.py`, `PAPER_TO_CODE.md`, `notebooks/`, `results/` | Belum tersedia pada *base code* awal. | Seluruh skrip evaluasi statistik, benchmark ONNX, pemetaan kode, 3 notebook Colab/Kaggle, dan rekap CSV hasil telah ditambahkan. | ✅ |

---

## 5. Struktur Repositori

```text
.
├── .gitignore                 # Abaikan bobot besar (.pt, .onnx), zip, cache, log
├── README.md                  # Dokumentasi utama, protokol, hasil evaluasi, & panduan jalankan kode
├── PAPER_TO_CODE.md           # Peta detail konsep, arsitektur, persamaan (1)–(6), & tabel paper ke kode
├── requirements.txt           # Daftar dependensi Python lengkap
├── main.py                    # Entrypoint CLI training & evaluasi (baseline & eksperimen)
├── preprocessing.py           # Loading HuggingFace, filter 81 kelas, split 100/15/25, augmentasi 7x, square-pad
├── model.py                   # Definisi 3 arsitektur inti (Si-Recon, Si-DSC, Li-Net) + 4 baseline pembanding
├── train.py                   # Training loop, CE/Focal loss, Adam/AdamW/SGD, CosineAnnealingLR, auto-resume
├── test.py                    # Evaluasi metrik Eq. (1)–(5), preds_*.npz, confusion matrix, Macro ROC, export ONNX
├── mcnemar_test.py            # Uji statistik McNemar mid-P (Eq. 6 & Tabel IV)
├── benchmark_onnx.py          # Benchmark Params, MACs, Memory (onnx-tool) & FPS/CPU (onnxruntime)
├── notebooks/                 # Notebook self-contained untuk Google Colab / Kaggle GPU (Batch 512)
│   ├── 01_Si_Recon_Reproduction_and_Experiments.ipynb
│   ├── 02_Si_DSC_Reproduction_and_Experiments.ipynb
│   └── 03_Li_Net_Reproduction_and_Experiments.ipynb
└── results/                   # Rekap hasil evaluasi CSV (Tabel II–V laporan)
    ├── summary_table2_baseline.csv
    ├── summary_table3_experiments.csv
    ├── summary_table4_mcnemar.csv
    └── summary_table5_onnx_benchmark.csv
```

---

## 6. Panduan Menjalankan Kode

### 6.1 Instalasi Dependensi
```bash
git clone https://github.com/hawaricracker/DeeepLearrrrningg2.git
cd DeeepLearrrrningg2
pip install -r requirements.txt
```

### 6.2 Menjalankan Reproduksi & 3 Eksperimen Tambahan via CLI (`batch_size=512`)
```bash
# Baseline (Direct Resize 64x64, Adam lr=1e-3, CE Loss, 120 epoch, batch=512)
python main.py --model Si-Recon --epoch 120 --size 64 --batch-size 512 --run-name baseline_paper
python main.py --model Si-DSC   --epoch 120 --size 64 --batch-size 512 --run-name baseline_paper
python main.py --model linet    --epoch 120 --size 64 --batch-size 512 --run-name baseline_paper

# Exp 1: Square Pad (border median) -> Resize 64x64
python main.py --model Si-DSC --batch-size 512 --square-pad --run-name exp1_square_pad

# Exp 2: Square Pad + Label Smoothing (0.1) + Dropout (0.3) + AdamW
python main.py --model Si-DSC --batch-size 512 --square-pad --dropout 0.3 --label-smoothing 0.1 --optimizer adamw --weight-decay 1e-4 --eta-min 1e-6 --run-name exp2_adamw

# Exp 3: Square Pad + Label Smoothing (0.1) + Dropout (0.3) + SGD Nesterov
# (Gunakan --lr 0.05 untuk Si-Recon & Si-DSC; --lr 0.03 untuk linet)
python main.py --model Si-DSC --batch-size 512 --square-pad --dropout 0.3 --label-smoothing 0.1 --optimizer sgd --lr 0.05 --weight-decay 5e-4 --eta-min 1e-5 --run-name exp3_sgd
python main.py --model linet  --batch-size 512 --square-pad --dropout 0.3 --label-smoothing 0.1 --optimizer sgd --lr 0.03 --weight-decay 5e-4 --eta-min 1e-5 --run-name exp3_sgd
```
*(Untuk menjalankan persis konfigurasi batch size paper asli, ganti `--batch-size 512` menjadi `--batch-size 16`. Arsitektur pembanding tambahan `efficientnet`, `shufflenet`, `mobilenet`, `yolo` juga didukung lewat argumen `--model`.)*

### 6.3 Menjalankan via Notebook (Google Colab / Kaggle GPU)
Buka langsung salah satu notebook *self-contained* di folder [`notebooks/`](notebooks/):
- [`notebooks/01_Si_Recon_Reproduction_and_Experiments.ipynb`](notebooks/01_Si_Recon_Reproduction_and_Experiments.ipynb)
- [`notebooks/02_Si_DSC_Reproduction_and_Experiments.ipynb`](notebooks/02_Si_DSC_Reproduction_and_Experiments.ipynb)
- [`notebooks/03_Li_Net_Reproduction_and_Experiments.ipynb`](notebooks/03_Li_Net_Reproduction_and_Experiments.ipynb)

### 6.4 Menjalankan Uji Statistik McNemar & Benchmark ONNX
```bash
# Uji McNemar mid-P antara Si-Recon dan Si-DSC (Eq. 6 & Tabel IV)
python mcnemar_test.py --pred-a results/preds_Si-Recon_baseline_paper.npz --pred-b results/preds_Si-DSC_baseline_paper.npz

# Benchmark ONNX (Params, MACs, Memory via onnx-tool & FPS/CPU via onnxruntime)
python benchmark_onnx.py --onnx-dir results/ --runs 1000 --out results/benchmark_table5.csv
```

---

## 7. Checklist Luaran Akhir

- [x] Pipeline data 100% sesuai paper (81 kelas, split `100/15/25` = `11.340` citra, `64×64` grayscale, seed `13`).
- [x] Reproduksi 3 arsitektur utama (`Si-Recon`, `Si-DSC`, `Li-Net`) pada `batch_size=512` selesai & dianalisis.
- [x] 3 Eksperimen tambahan (*Square Pad*, *AdamW + Label Smoothing + Dropout*, *SGD Nesterov + Label Smoothing + Dropout*) selesai untuk seluruh 3 arsitektur (12 skenario total).
- [x] Uji statistik McNemar mid-P (`Si-Recon` vs `Si-DSC` & perbandingan vs `Li-Net`) selesai.
- [x] Benchmark ONNX (`Params`, `MACs`, ukuran `.onnx`, dan `ONNXRuntime CPU FPS`) selesai.
- [x] `PAPER_TO_CODE.md` & rekap CSV di `results/` sinkron dengan Laporan Teknis IEEE.
- [x] Laporan Teknis format **IEEE (5 halaman PDF)** selesai disusun.
- [x] Tautan **Video Penjelasan YouTube (maks. 15 menit)** telah ditambahkan (`https://youtu.be/ioNOpdCxaTk`).
- [x] Slide presentasi (10 slide PDF) siap di `docs/Slide-DL-RA-Kelompok-5.pdf` & siap Q&A seluruh 6 lingkup.
- [x] Tag rilis GitHub **`v1.0`**.
