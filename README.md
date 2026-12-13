# Reimplementasi Paper Deep Learning: Benchmarking Lightweight CNN Architectures for Plankton Classification

Repositori ini berisi implementasi ulang (reproduksi), eksperimen peningkatan kinerja, dan dokumentasi proyek **Tugas Besar Deep Learning** berdasarkan paper:

> M. F. Hawari, E. Prakasa, A. Bisri, D. R. Noerdjito, A. Rachman, and M. C. T. Manullang, **"Benchmarking Lightweight CNN Architectures for Plankton Classification on Raspberry Pi 5,"** *2026 International Conference on Information Technology Research and Innovation (ICITRI)*, 2026, pp. 1–6, doi: `10.1109/ICITRI71999.2026.11751264`.

---

## 1. Anggota Kelompok & Peran Utama

| Anggota | Nama | NIM | GitHub | Peran Utama |
|---|---|---|---|---|
| **Anggota 1** | M. Royhan Alfitra | `123140146` | *(Isi GitHub)* | Data Pipeline (81 kelas), Protokol Reproduksi (Table I), Model Inti (`Si-Recon`, `Si-DSC`), & Uji McNemar |
| **Anggota 2** | M. Fadhil Hawari | `123140147` | `@hawaricracker` | Model Kompleks (`Li-Net`) & 4 Baseline (`YOLO26m-cls`, `MobileNetV3`, `ShuffleNetV2`, `EfficientNetB0`), Perbaikan `model.py` |
| **Anggota 3** | Muhammad Rafly Yahya Ramadhan | `123140148` | *(Isi GitHub)* | Eksperimen Peningkatan Kinerja (Square Pad, Label Smoothing, Dropout, Optimizer), ONNX Benchmarking, & Integrasi Luaran (`v1.0`) |

> **Catatan Q&A Presentasi:** Sesuai ketentuan tugas besar, setiap anggota **wajib memahami dan mampu menjelaskan seluruh 6 lingkup kode** (preprocessing, arsitektur, training/validasi, pengujian, modifikasi peningkatan, dan protokol perbandingan), bukan hanya bagian yang dikerjakannya sendiri.

---

## 2. Ringkasan Protokol Paper & Target Ambang Kinerja

### 2.1 Protokol Dataset & Training (Wajib untuk Reproduksi Baseline)
- **Dataset:** [`nf-whoi/whoi-plankton-small`](https://huggingface.co/datasets/nf-whoi/whoi-plankton-small) (57.999 gambar, 100 kelas).
- **Filtering Kelas:** Kelas dengan jumlah `< 100` gambar pada subset `train` dibuang → tersisa **81 kelas**.
- **Split Seimbang per Kelas:**
  - Train: `100` gambar/kelas → **8.100 gambar**
  - Validation: `15` gambar/kelas → **1.215 gambar**
  - Test: `25` gambar/kelas → **2.025 gambar**
  - Total: **11.340 gambar**
- **Preprocessing & Augmentasi:**
  - Konversi ke **Grayscale (1 channel)**, resize ke **`64 × 64`**, normalisasi piksel ke rentang **`[0, 1]`**.
  - Augmentasi (hanya pada data latih): *horizontal flip*, *vertical flip*, **3× random rotation**, dan *zoom* (`1.15–1.3×`).
- **Konfigurasi Hyperparameter (Table I Paper):**
  - Random Seed: `13`
  - Loss Function: `CrossEntropyLoss` (standar)
  - Optimizer: `Adam`
  - Learning Rate: `0.001` (`1e-3`)
  - Batch Size: `16`
  - LR Scheduler: `CosineAnnealingLR`
  - Epochs: `120`
  - Model Selection: Best checkpoint berdasarkan **validation accuracy tertinggi**.
- **Metrik Evaluasi (Eq. 1–5):** Accuracy, Macro Recall, Macro F1-Score, Macro Specificity, Macro ROC-AUC (OvR), Confusion Matrix, dan **McNemar's mid-P test** (Eq. 6) antara `Si-Recon` dan `Si-DSC`.

### 2.2 Target Reproduksi (Ambang Capaian ≥ 95% untuk Nilai Penuh)
Capaian dihitung sebagai `Hasil Reproduksi ÷ Angka Paper`. Target minimal untuk status **Tercapai (100% nilai reproduksi)** adalah **≥ 95%**.

#### Fase 1 — Prioritas Coaching Clinic 2 (Target: Rabu, 9 Des 2026)
| Model | Akurasi Paper | Target ≥ 95% | Hasil Reproduksi | Capaian (%) | Status | PIC |
|---|---:|---:|---:|---:|---|---|
| **Si-Recon** | 79.95% | **≥ 75.95%** | `TBD` | `TBD` | ⬜ Todo | Anggota 1 |
| **Si-DSC** | 79.75% | **≥ 75.76%** | `TBD` | `TBD` | ⬜ Todo | Anggota 1 |
| **Li-Net** | 72.69% | **≥ 69.06%** | `TBD` | `TBD` | ⬜ Todo | Anggota 2 |

#### Fase 2 — Melengkapi 4 Model Baseline (Target: 10–12 Des 2026)
| Model | Akurasi Paper | Target ≥ 95% | Hasil Reproduksi | Capaian (%) | Status | PIC |
|---|---:|---:|---:|---:|---|---|
| **EfficientNetB0** | 67.75% | **≥ 64.36%** | `TBD` | `TBD` | ⬜ Todo | Anggota 2 |
| **YOLO26m-cls** | 67.41% | **≥ 64.04%** | `TBD` | `TBD` | ⬜ Todo | Anggota 2 |
| **ShuffleNetV2** | 66.72% | **≥ 63.38%** | `TBD` | `TBD` | ⬜ Todo | Anggota 2 |
| **MobileNetV3** | 56.20% | **≥ 53.39%** | `TBD` | `TBD` | ⬜ Todo | Anggota 2 |

### 2.3 Protokol Inference Benchmarking (Penyesuaian Non-Raspberry Pi 5)
Karena kelompok tidak memiliki perangkat keras **Raspberry Pi 5**, reproduksi Table IV disesuaikan secara transparan dan terkontrol:
1. **Metrik Hardware-Independent (Identik dengan Paper):** Jumlah Parameter (`Param`), Multiply-Accumulate Operations (`MACs`), dan ukuran model/memory footprint diukur dari file `.onnx` menggunakan **`onnx-tool`**.
2. **Metrik Inference Runtime (Terkontrol pada Perangkat Tim):** Kecepatan inferensi (`FPS` / latency ms) dan penggunaan memori/CPU diukur menggunakan **`onnxruntime`** (CPU & GPU di Google Colab / Kaggle / lokal) dengan protokol input yang sama (gambar acak `64–512 px` yang di-preprocess identik ke `64×64` grayscale). Selisih lingkungan perangkat keras akan dianalisis secara eksplisit di laporan IEEE.

---

## 3. Audit Kode Awal & Daftar Perbaikan Wajib

Berdasarkan pemeriksaan kode awal di repositori (`main.py`, `preprocessing.py`, `model.py`, `train.py`, `test.py`, `requirements.txt`), terdapat beberapa ketidaksesuaian dengan protokol paper dan bug teknis yang **wajib diperbaiki terlebih dahulu**:

| No | File | Temuan Gap / Bug | Tindakan Perbaikan | PIC | Status |
|---|---|---|---|---|---|
| 1 | `preprocessing.py`, `main.py` | `maks_sampel = 55000` dan `prohibited_label = []` tidak memfilter kelas `< 100` dan tidak membatasi split `100/15/25` per kelas (masih 100 kelas imbalanced, bukan 81 kelas / 11.340 gambar). | Implementasikan filter `count(train) >= 100` (81 kelas) dan batasi sampling deterministik (seed 13): `100` train, `15` val, `25` test per kelas, plus opsi `--square-pad`. | Anggota 1 | ✅ |
| 2 | `main.py`, `train.py` | Memakai `Focal_Loss` + `weighted_class` dan `LR = 5e-3`, sedangkan Table I paper memakai `CrossEntropyLoss` dan `LR = 1e-3`. | Jadikan `CrossEntropyLoss` dan `LR = 1e-3` sebagai default baseline paper; sediakan flag CLI (`--lr`, `--loss`, `--optimizer`, `--label-smoothing`, `--weight-decay`, `--dropout`, `--square-pad`) untuk eksperimen tambahan. | Anggota 1 | ✅ |
| 3 | `model.py` | `ShuffleNetV2` dan `EfficientNetB0` belum ada di `create_model()`. | Tambahkan `shufflenet_v2_x0_5(weights=None)` (sesuai 0.42M params Table IV paper) dan `efficientnet_b0(weights=None)` dari `torchvision.models`, modifikasi conv pertama ke `in_channels=1` dan head akhir ke `num_classes` (trained from scratch). | Anggota 2 | ✅ |
| 4 | `model.py` | `mobilenet`: lupa `.to(device)`, `bias=old_conv.bias` (harus boolean `old_conv.bias is not None`), dan hardcode `81` kelas. | Perbaiki konstruktor `Conv2d`, gunakan `num_classes`, dan pindahkan model ke `device`. | Anggota 2 | ✅ |
| 5 | `model.py`, `train.py`, `test.py` | `yolo`: lupa `.to(device)`, butuh file `yolo26m-cls.pt` yang tidak ada di repo, dan output eval Ultralytics berupa tuple `(probs, logits)`. | Muat arsitektur `yolo26m-cls` via `ultralytics` (unduh otomatis jika belum ada) dengan reset parameter from scratch, pindah ke `device`, dan seragamkan ekstraksi raw logits via `extract_logits()`. | Anggota 2 | ✅ |
| 6 | `test.py` | Belum menyimpan prediksi mentah (`y_true`, `y_pred`) ke `.npz` sehingga belum bisa dipakai untuk McNemar's test. | Simpan `preds_{tag}.npz`, `per_class_{tag}.csv`, `metrics_{tag}.json`, Macro ROC curve, dan export ONNX (`opset 17`). | Anggota 1 / 3 | ✅ |
| 7 | `requirements.txt`, `.gitignore` | Belum lengkap (`datasets`, `torchvision`, `onnx`, `onnxruntime`, `onnx-tool`, `scipy`, `ultralytics`, `psutil` belum tercantum) dan belum ada `.gitignore`. | Lengkapi `requirements.txt` (hapus stdlib `argparse`) dan tambahkan `.gitignore`. | Anggota 2 | ✅ |
| 8 | *(File Baru)* | Belum ada skrip uji McNemar, skrip benchmark ONNX, `PAPER_TO_CODE.md`, dan notebook Colab/Kaggle. | Buat `mcnemar_test.py`, `benchmark_onnx.py`, `PAPER_TO_CODE.md`, dan masukkan 3 notebook inti ke `notebooks/`. | Anggota 1 & 3 | ✅ |

---

## 4. Rencana Eksperimen Tambahan (1–3 Eksperimen Peningkatan Kinerja)

Pada paper asli, model terbaik (`Si-Recon` dan `Si-DSC`) mengalami **overfitting yang cukup besar**: mencapai **100% training accuracy**, tetapi hanya **~79.3% validation accuracy** dan **~79.75%–79.95% test accuracy**.

Untuk memenuhi syarat **1–3 eksperimen tambahan** yang berpotensi meningkatkan kinerja, kita akan menguji strategi regularisasi pada model terbaik (`Si-DSC` dan/atau `Si-Recon`) menggunakan **split test yang 100% identik** dengan baseline paper:

| ID | Nama Eksperimen | Perubahan dari Baseline Paper | Hipotesis | Target Evaluasi |
|---|---|---|---|---|
| **Exp-1** | **Square Pad → Resize (Ablation Resize)** | Ganti *Direct Resize* `64×64` → **Square Pad (border median) → Resize `64×64`** (`--square-pad`), hyperparameter lain tetap persis Table I paper. | Menjaga rasio aspek morfologi spesies plankton memanjang (*Guinardia*, *Mix_elongated*, *Rhizosolenia*) agar tidak terdistorsi. | Accuracy, Macro F1, Error Analysis kelas memanjang |
| **Exp-2** | **Square Pad + Label Smoothing + Dropout + AdamW** | Square Pad + `CrossEntropyLoss(label_smoothing=0.1)` + `Dropout(0.3)` + `AdamW(lr=1e-3, weight_decay=1e-4)`. | Menekan overfitting (`100%` train vs ~`79%` val) dan overconfidence pada 81 kelas plankton yang mirip. | Accuracy, Macro F1, ROC-AUC, Gap Train-Val |
| **Exp-3** | **Square Pad + Label Smoothing + Dropout + SGD Nesterov** | Square Pad + `label_smoothing=0.1` + `Dropout(0.3)` + `SGD(lr=0.05/0.03, momentum=0.9, nesterov=True, weight_decay=5e-4)`. | Membandingkan generalisasi optimizer non-adaptif (SGD Nesterov) vs adaptif (Adam/AdamW) tanpa menambah MACs/parameter saat inferensi. | Accuracy, Macro F1, Confusion Matrix kelas sulit |

> **Keunggulan strategi ini:** Ketiga eksperimen ini **tidak menambah jumlah parameter maupun MACs saat inferensi** (Dropout & augmentasi hanya aktif saat training), sehingga tetap mempertahankan keunggulan efisiensi komputasi `Si-DSC`!

---

## 5. Pembagian Workflow Detail untuk 3 Anggota

### Anggota 1 — *Data Pipeline, Core Models & Statistical Validation*
1. **Setup & Perbaikan Pipeline Data (`preprocessing.py`, `main.py`, `train.py`):**
   - Implementasi filtering 81 kelas (`count >= 100` di train) & split seimbang `100/15/25` dengan `seed=13`.
   - Verifikasi jumlah sampel tepat: `8.100 train`, `1.215 val`, `2.025 test` (total `11.340`).
   - Kembalikan default training ke Table I paper (`CrossEntropyLoss`, `Adam`, `LR=1e-3`, `Batch=16`, `CosineAnnealingLR`, `120 epoch`).
   - Tambahkan dukungan CLI argumen fleksibel (`--loss`, `--lr`, `--weight-decay`, `--label-smoothing`, `--dropout`, `--aug-mode`, `--save-dir`).
2. **Training & Evaluasi Model Inti (Colab/Kaggle GPU):**
   - Jalankan reproduksi **Si-Recon** (120 epoch) dan **Si-DSC** (120 epoch).
   - Simpan log training, curve plot, confusion matrix, ROC curve, `.pt`, `.onnx`, dan `preds_*.npz`.
3. **Uji Statistik:**
   - Buat skrip `mcnemar_test.py` untuk mereproduksi Table III & Eq. 6 (mid-P McNemar's test antara `Si-Recon` dan `Si-DSC`).
4. **Dokumentasi & Presentasi:**
   - Isi bagian *Dataset, Preprocessing, Training Setup, Si-Recon, Si-DSC, McNemar Test* pada `PAPER_TO_CODE.md` dan Laporan IEEE.
   - Siapkan segmen penjelasan Video YouTube (≤ 5 menit).

### Anggota 2 — *Complex Reference & Baseline Models*
1. **Perbaikan & Penambahan Arsitektur (`model.py`, `requirements.txt`):**
   - Perbaiki bug pada `mobilenet` dan `yolo` (device placement, `bias` boolean, `num_classes`, output logits).
   - Implementasikan `shufflenet` (`ShuffleNetV2`) dan `efficientnet` (`EfficientNetB0`) dengan input 1-channel grayscale & 81 kelas (from scratch, `weights=None`).
   - Lengkapi `requirements.txt` dan buat notebook runner standar untuk Google Colab / Kaggle (`notebooks/run_training.ipynb`).
2. **Training & Evaluasi 5 Model (Colab/Kaggle GPU):**
   - **Prioritas 1 (untuk Coaching Clinic 2):** Jalankan reproduksi **Li-Net** (120 epoch).
   - **Prioritas 2 (10–12 Des):** Jalankan reproduksi **EfficientNetB0**, **ShuffleNetV2**, **MobileNetV3**, dan **YOLO26m-cls** (masing-masing 120 epoch).
   - Kumpulkan seluruh metrik Table II ke dalam satu tabel rekap (`results/summary_table2.csv`).
3. **Dokumentasi & Presentasi:**
   - Isi bagian *Arsitektur Li-Net & 4 Baseline* serta tabel hasil reproduksi pada `PAPER_TO_CODE.md` dan Laporan IEEE.
   - Siapkan segmen penjelasan Video YouTube (≤ 5 menit).

### Anggota 3 — *Improvement Experiments, ONNX Benchmarking & Deliverables Lead*
1. **Eksperimen Peningkatan Kinerja (Exp-1, Exp-2, Exp-3):**
   - Setelah baseline `Si-DSC` & `Si-Recon` selesai dari Anggota 1, jalankan 3 skenario eksperimen regularisasi/augmentasi/label smoothing di Colab/Kaggle GPU.
   - Lakukan analisis error (perbandingan confusion matrix sebelum vs sesudah perbaikan, terutama pada kelas sulit seperti *pennates_on_diatoms*, *other_interaction*, *diatom_flagellate*).
2. **ONNX Benchmarking (`benchmark_onnx.py`):**
   - Kumpulkan seluruh file `.onnx` dari 7 model (hasil Anggota 1 & 2).
   - Hitung `Params`, `MACs`, ukuran model/memory footprint (`onnx-tool`), dan `FPS / Latency` (`onnxruntime` di CPU/GPU Colab/lokal) untuk menyusun tabel perbandingan adaptasi Table IV.
3. **Integrasi Luaran & Quality Control:**
   - Mengompilasi dan merapikan **Laporan Teknis IEEE (4–6 halaman PDF)** dari kontribusi ke-3 anggota.
   - Menyusun **Slide Presentasi** (untuk 5 menit penyampaian inti) dan mengedit/menggabungkan **Video YouTube (≤ 15 menit)**.
   - Memverifikasi bahwa repo bisa dijalankan mulus dari instruksi `README.md`, melengkapi `PAPER_TO_CODE.md`, dan merilis tag **`v1.0`** sebelum Senin, 14 Des 23:59 WIB.

---

## 6. Timeline Eksekusi Harian (8 Des – 16 Des 2026)

| Tanggal | Fokus Utama | Tugas Anggota 1 | Tugas Anggota 2 | Tugas Anggota 3 |
|---|---|---|---|---|
| **Selasa, 8 Des (Malam)** | Sinkronisasi & Fix Kode Inti | Fix `preprocessing.py` (81 kelas, 100/15/25) & `train.py` (CE Loss, LR `1e-3`); push ke `dev` | Lengkapi `requirements.txt`, cek `Li-Net`, siapkan notebook runner Colab/Kaggle | Rancang skrip `benchmark_onnx.py` & kerangka `PAPER_TO_CODE.md` + template IEEE |
| **Rabu, 9 Des** | **Coaching Clinic 2** (Fase 1) | Training & evaluasi **`Si-Recon`** & **`Si-DSC`** (120 epoch) di Colab/Kaggle | Training & evaluasi **`Li-Net`** (120 epoch) di Colab/Kaggle; mulai fix `MobileNetV3`, `ShuffleNetV2`, `EfficientNetB0` | Uji `benchmark_onnx.py` pada 3 model Fase 1; susun laporan kemajuan Coaching Clinic 2 |
| **Kamis, 10 Des** | Fase 2 Baselines & Exp-1 | Buat & jalankan `mcnemar_test.py` (`Si-Recon` vs `Si-DSC`); verifikasi capaian ≥ 95% | Training **`EfficientNetB0`** & **`ShuffleNetV2`** (120 epoch) | Jalankan **Exp-1** (Label Smoothing + AdamW) pada `Si-DSC`/`Si-Recon` |
| **Jumat, 11 Des** | Lengkapi Baseline & Exp-2/3 | Re-run / debugging jika ada model < 95%; mulai tulis `PAPER_TO_CODE.md` & bagian Metodologi IEEE | Training **`MobileNetV3`** & **`YOLO26m-cls`** (120 epoch) | Jalankan **Exp-2** (Dropout) & **Exp-3** (Augmentasi + kombinasi terbaik) |
| **Sabtu, 12 Des** | Benchmark & Analisis Error | Finalisasi hasil Fase 1 & bagian Laporan IEEE | Finalisasi tabel hasil seluruh 7 model (Table II) & bagian Arsitektur IEEE | Benchmark ONNX 7 model + model terbaik; analisis confusion matrix & hasil eksperimen |
| **Minggu, 13 Des** | Drafting Luaran Lengkap | Tulis draf final bagiannya di Laporan IEEE, Slide, & rekam bagian Video YouTube | Tulis draf final bagiannya di Laporan IEEE, Slide, & rekam bagian Video YouTube | Gabungkan Laporan IEEE (cek batas 4–6 hal.), Slide, & edit Video YouTube (≤ 15 mnt) |
| **Senin, 14 Des (≤ 23:59 WIB)** | **PENGUMPULAN AKHIR** | Review kode & uji reproducibility dari `README.md` | Review kode & cek semua link/plot/tabel | Upload Video YouTube, finalisasi PDF IEEE + Slide, merge ke `main`, buat **tag `v1.0`**, & submit |
| **Selasa, 15 Des** | Cross-Training & Dry Run Q&A | Sesi bedah kode bersama (semua anggota saling menjelaskan 6 lingkup slide 8) & simulasi presentasi 5 menit + Q&A 10 menit | | |
| **Rabu, 16 Des** | **PRESENTASI TUGAS BESAR** | Presentasi 5 menit + Tanya Jawab 10 menit di kelas | | |

---

## 7. Alur Kerja Git & Manajemen Komputasi (Colab / Kaggle)

### 7.1 Strategi Branching Git
Agar tidak terjadi konflik kode saat bekerja paralel:
- `main` — Branch stabil (hanya menerima merge yang sudah diuji; sumber tag rilis `v1.0`).
- `dev` — Branch integrasi harian.
- `feat/a1-pipeline-core` — Pekerjaan Anggota 1 (`preprocessing.py`, `train.py`, `main.py`, `mcnemar_test.py`).
- `feat/a2-models-baselines` — Pekerjaan Anggota 2 (`model.py`, `requirements.txt`, notebook runner).
- `feat/a3-experiments-bench` — Pekerjaan Anggota 3 (eksperimen regularisasi, `benchmark_onnx.py`, `PAPER_TO_CODE.md`).

**Aturan Penting Repositori:**
- **Jangan commit file bobot besar (`.pt`, `.onnx`) atau cache dataset mentah ke Git** (gunakan `.gitignore`; simpan checkpoint besar di Google Drive / GitHub Release jika perlu, dan commit hanya skrip, log ringkas `.log`/`.csv`, serta gambar grafik `.png` penting).
- Gunakan format commit yang jelas: `feat(preprocess): filter 81 classes with 100/15/25 split`, `fix(model): add device placement for mobilenet`, `exp(sidsc): add label smoothing 0.1 and adamw`.

### 7.2 Tips Praktis Training di Google Colab / Kaggle GPU (T4 / P100)
- **Waktu Training:** Dengan dataset `8.100` gambar × 7 varian augmentasi (`56.700` gambar `64×64` grayscale) dan `batch_size=16`, satu model lightweight (120 epoch) di GPU T4/P100 biasanya memakan waktu sekitar **25–60 menit** (tergantung arsitektur).
- **Hindari Bottleneck RAM/CPU:**
  - Di Kaggle (GPU T4×2 / P100, kuota 30 jam/minggu per akun → 3 anggota = **90 jam GPU/minggu**!), sangat cukup untuk melatih seluruh 7 model + 3 eksperimen secara paralel!
  - Di Google Colab, selalu mount Google Drive untuk menyimpan `best_model_{model}.pt`, `training_{model}.log`, dan `preds_{model}.npz` agar aman jika runtime terputus.
- **Paralelisasi 3 Akun:** Setiap anggota dapat menjalankan model berbeda secara bersamaan di akun Kaggle/Colab masing-masing dengan seed yang sama (`seed=13`) agar hasil konsisten.

---

## 8. Struktur Repositori (Target Rilis `v1.0`)

```text
.
├── .gitignore                 # Abaikan bobot besar (.pt, .onnx), zip, cache, log
├── README.md                  # Dokumentasi utama, rancangan kerja, & panduan reproduksi
├── PAPER_TO_CODE.md           # Peta detail konsep/persamaan/tabel paper ke file & kode
├── requirements.txt           # Daftar dependensi Python lengkap
├── main.py                    # Entrypoint utama training & evaluasi (baseline & eksperimen)
├── preprocessing.py           # Loading HuggingFace, filter 81 kelas, split 100/15/25, augmentasi, square-pad
├── model.py                   # Definisi 7 arsitektur paper (+ opsi Dropout eksperimen)
├── train.py                   # Training loop, CE/Focal loss, Adam/AdamW/SGD, CosineAnnealingLR
├── test.py                    # Evaluasi metrik (Eq. 1–5), preds_*.npz, confusion matrix, Macro ROC, export ONNX
├── mcnemar_test.py            # Uji statistik McNemar mid-P (Table III & Eq. 6)
├── benchmark_onnx.py          # Benchmark Params, MACs, Memory (onnx-tool) & FPS/CPU (onnxruntime)
├── notebooks/                 # Notebook runner self-contained untuk Google Colab / Kaggle GPU
│   ├── 01_Si_Recon_Reproduction_and_Experiments.ipynb
│   ├── 02_Si_DSC_Reproduction_and_Experiments.ipynb
│   └── 03_Li_Net_Reproduction_and_Experiments.ipynb
└── results/                   # Output training, rekap metrik CSV, grafik, confusion matrix
```

---

## 9. Panduan Menjalankan Kode

### 9.1 Instalasi Dependensi
```bash
git clone https://github.com/hawaricracker/DeeepLearrrrningg2.git
cd DeeepLearrrrningg2
pip install -r requirements.txt
```

### 9.2 Menjalankan Reproduksi Baseline Paper & Eksperimen (CLI)
```bash
# Fase 1: 3 Model Utama (Baseline persis Table I Paper)
python main.py --model Si-Recon --epoch 120 --size 64
python main.py --model Si-DSC --epoch 120 --size 64
python main.py --model linet --epoch 120 --size 64

# Fase 2: 4 Model Baseline (from scratch, grayscale 1-ch, 81 kelas)
python main.py --model efficientnet --epoch 120 --size 64
python main.py --model shufflenet --epoch 120 --size 64
python main.py --model mobilenet --epoch 120 --size 64
python main.py --model yolo --epoch 120 --size 64

# Contoh Eksperimen Peningkatan Kinerja pada Si-DSC:
# Exp-1: Square Pad (border median) -> Resize 64x64
python main.py --model Si-DSC --square-pad --run-name exp1_square_pad

# Exp-2: Square Pad + Label Smoothing (0.1) + Dropout (0.3) + AdamW
python main.py --model Si-DSC --square-pad --dropout 0.3 --label-smoothing 0.1 --optimizer adamw --weight-decay 1e-4 --eta-min 1e-6 --run-name exp2_adamw

# Exp-3: Square Pad + Label Smoothing (0.1) + Dropout (0.3) + SGD Nesterov
python main.py --model Si-DSC --square-pad --dropout 0.3 --label-smoothing 0.1 --optimizer sgd --lr 0.05 --weight-decay 5e-4 --eta-min 1e-5 --run-name exp3_sgd
```

### 9.3 Menjalankan Uji Statistik & Benchmark ONNX
```bash
# Uji McNemar mid-P antara Si-Recon dan Si-DSC (Table III & Eq. 6)
python mcnemar_test.py --pred-a results/preds_Si-Recon.npz --pred-b results/preds_Si-DSC.npz

# Benchmark ONNX (Params, MACs, Memory via onnx-tool & FPS/CPU via onnxruntime)
python benchmark_onnx.py --onnx-dir results/ --runs 1000 --out results/benchmark_table4.csv
```

---

## 10. Checklist Luaran Akhir (Deadline: Senin, 14 Des 2026, 23:59 WIB)

- [x] Pipeline data 100% sesuai paper (81 kelas, split 100/15/25 = 11.340 gambar, `64×64` grayscale, seed `13`).
- [ ] Reproduksi 3 model utama (`Si-Recon`, `Si-DSC`, `Li-Net`) siap untuk Coaching Clinic 2 (9 Des).
- [ ] Reproduksi lengkap 7 model paper dengan capaian target **≥ 95%** angka paper.
- [ ] Uji statistik McNemar mid-P (`Si-Recon` vs `Si-DSC`) selesai *(skrip `mcnemar_test.py` sudah siap)*.
- [ ] Benchmark ONNX (`Params`, `MACs`, `Memory`, `FPS`) selesai + analisis perbedaan perangkat keras *(skrip `benchmark_onnx.py` sudah siap)*.
- [ ] 1–3 Eksperimen tambahan (Square Pad, Label Smoothing + Dropout + AdamW, SGD Nesterov) selesai & dianalisis *(kode & notebook sudah siap)*.
- [x] `PAPER_TO_CODE.md` lengkap memetakan persamaan, arsitektur, dan protokol paper ke kode.
- [ ] Kode terverifikasi dapat dijalankan langsung mengikuti instruksi di `README.md`.
- [ ] Laporan Teknis format **IEEE (4–6 halaman PDF)** lengkap dengan tabel, grafik, dan sitasi.
- [ ] Video penjelasan **YouTube (maks. 15 menit)** dengan ketiga anggota tampil menjelaskan bagiannya.
- [ ] Slide presentasi (5 menit inti) siap & ketiga anggota telah latihan Q&A untuk seluruh 6 lingkup.
- [ ] Repositori GitHub diberi tag rilis **`v1.0`**.
