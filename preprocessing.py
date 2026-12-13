import os
import time
import random as rd
from collections import Counter

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset

SIZE = 64  # default ukuran input sesuai paper (64x64)


def set_seed(seed: int = 13, deterministic: bool = False):
    """Set random seed untuk Python, NumPy, dan PyTorch (CPU/GPU)."""
    rd.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def get_border_fill_value(pil_img: Image.Image) -> int:
    """Ambil median intensitas piksel tepi agar warna padding menyatu dengan latar mikroskop."""
    arr = np.array(pil_img, dtype=np.uint8)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    return int(np.median(border))


def pad_to_square(pil_img: Image.Image) -> Image.Image:
    """Buat citra non-persegi menjadi persegi dengan border-median padding."""
    w, h = pil_img.size
    if w == h:
        return pil_img
    side = max(w, h)
    fill_val = get_border_fill_value(pil_img)
    canvas = Image.new("L", (side, side), color=fill_val)
    canvas.paste(pil_img, ((side - w) // 2, (side - h) // 2))
    return canvas


def resize_image(pil_img: Image.Image, size: int = 64, square_pad: bool = False) -> Image.Image:
    """Resize ke (size, size) dengan opsi Square Padding sebelum resize."""
    if square_pad:
        pil_img = pad_to_square(pil_img)
    return pil_img.resize((size, size), Image.BILINEAR)


def zoom_pil(pil_orig: Image.Image, size: int = 64, square_pad: bool = False) -> np.ndarray:
    """Zoom acak 1.15-1.30x sesuai protokol augmentasi paper (Section III-A)."""
    base_img = pad_to_square(pil_orig) if square_pad else pil_orig
    arr = np.array(base_img, dtype=np.uint8)
    h, w = arr.shape
    zoom_factor = np.random.uniform(1.15, 1.30)

    new_h = max(1, int(h / zoom_factor))
    new_w = max(1, int(w / zoom_factor))
    y1 = (h - new_h) // 2
    x1 = (w - new_w) // 2
    cropped = arr[y1 : y1 + new_h, x1 : x1 + new_w]
    zoomed = Image.fromarray(cropped).resize((w, h)).resize((size, size), Image.BILINEAR)
    return np.array(zoomed, dtype=np.uint8)


def _collect_balanced_split(hf_split, max_per_class: int, old_to_new: dict, split_name: str):
    """Ambil maksimal max_per_class gambar per kelas valid secara deterministik."""
    per_class_count = {new_idx: 0 for new_idx in old_to_new.values()}
    collected = []
    skipped = 0

    for item in hf_split:
        old_lbl = item["label"]
        if old_lbl not in old_to_new:
            continue
        new_lbl = old_to_new[old_lbl]
        if per_class_count[new_lbl] >= max_per_class:
            continue
        try:
            pil_gray = item["image"].convert("L")
        except Exception:
            skipped += 1
            continue
        collected.append({"image": pil_gray, "label": new_lbl})
        per_class_count[new_lbl] += 1

    min_c = min(per_class_count.values()) if per_class_count else 0
    max_c = max(per_class_count.values()) if per_class_count else 0
    print(
        f"  [{split_name:10s}] {len(collected):5d} gambar | "
        f"min/kelas={min_c}, max/kelas={max_c}, skipped={skipped}"
    )
    return collected


def load_and_filter_data(
    ds,
    min_train_samples: int = 100,
    train_per_class: int = 100,
    val_per_class: int = 15,
    test_per_class: int = 25,
):
    """
    Load WHOI-Plankton small dataset sesuai protokol paper (Section III-A & III-C):
    - Buang kelas dengan jumlah < min_train_samples (default 100) di train -> 81 kelas.
    - Ambil tepat 100 train / 15 val / 25 test per kelas -> total 11.340 gambar.
    """
    print("Counting & filtering dataset sesuai protokol paper...")
    train_label_counts = Counter(ds["train"]["label"])
    label_names = ds["train"].features["label"].names

    valid_old_labels = sorted(
        [lbl for lbl, cnt in train_label_counts.items() if cnt >= min_train_samples]
    )
    old_to_new = {old_lbl: new_idx for new_idx, old_lbl in enumerate(valid_old_labels)}
    new_map_label = {
        label_names[old_lbl]: (old_lbl, new_idx) for old_lbl, new_idx in old_to_new.items()
    }
    new_to_name = {new_idx: label_names[old_lbl] for old_lbl, new_idx in old_to_new.items()}

    print(f"Total kelas awal     : {len(train_label_counts)}")
    print(f"Kelas valid (>={min_train_samples:3d}) : {len(valid_old_labels)} (Target paper: 81)")

    data_train = _collect_balanced_split(ds["train"], train_per_class, old_to_new, "train")
    data_val = _collect_balanced_split(ds["validation"], val_per_class, old_to_new, "validation")
    data_test = _collect_balanced_split(ds["test"], test_per_class, old_to_new, "test")

    total = len(data_train) + len(data_val) + len(data_test)
    print(f"Total gambar terpilih: {total:,} (Target paper: 11,340)")

    return data_train, data_test, data_val, new_to_name, new_map_label


def augment_data(data_train, size: int = None, square_pad: bool = False, seed: int = 13):
    """
    Augmentasi 7x per gambar latih (Section III-A):
    3x random rotation (0-179 deg) + original + horizontal flip + vertical flip + zoom (1.15-1.30x).
    Disimpan sebagai array uint8 untuk menghemat RAM.
    """
    if size is None:
        size = SIZE or 64

    set_seed(seed)
    mode_str = "SQUARE_PAD + RESIZE" if square_pad else "DIRECT RESIZE (PAPER)"
    print(f"\nAugmenting {len(data_train)} train images [{mode_str}]...")
    t0 = time.time()

    n_train = len(data_train) * 7
    tr_X = np.empty((n_train, size, size), dtype=np.uint8)
    tr_y = np.empty((n_train,), dtype=np.int64)

    idx = 0
    for i, item in enumerate(data_train):
        pil_img = item["image"]
        if pil_img.mode != "L":
            pil_img = pil_img.convert("L")
        label = item["label"]

        resized_pil = resize_image(pil_img, size, square_pad=square_pad)
        img_orig = np.array(resized_pil, dtype=np.uint8)
        img_mirror = np.array(ImageOps.mirror(resized_pil), dtype=np.uint8)
        img_flip = np.array(ImageOps.flip(resized_pil), dtype=np.uint8)
        img_zoom = zoom_pil(pil_img, size, square_pad=square_pad)

        fill_val = get_border_fill_value(pil_img) if square_pad else 0
        rots = []
        for _ in range(3):
            angle = int(np.random.randint(180))
            rot_pil = pil_img.rotate(angle, expand=True, fillcolor=fill_val)
            rot_pil = resize_image(rot_pil, size, square_pad=square_pad)
            rots.append(np.array(rot_pil, dtype=np.uint8))

        for variant in rots + [img_orig, img_mirror, img_flip, img_zoom]:
            tr_X[idx] = variant
            tr_y[idx] = label
            idx += 1

        if (i + 1) % 2000 == 0 or (i + 1) == len(data_train):
            print(f"  Progress: {i + 1}/{len(data_train)} -> {idx:,} sampel ({time.time() - t0:.1f}s)")

    print(f"Augmentasi selesai: {tr_X.shape} (waktu: {time.time() - t0:.1f}s)")
    return tr_X, tr_y


def build_eval_arrays(data_split, size: int = None, square_pad: bool = False):
    """Konversi split val/test ke array uint8 (N, size, size) secara konsisten."""
    if size is None:
        size = SIZE or 64

    arr_X = np.empty((len(data_split), size, size), dtype=np.uint8)
    arr_y = np.empty((len(data_split),), dtype=np.int64)
    for i, item in enumerate(data_split):
        pil_img = item["image"]
        if pil_img.mode != "L":
            pil_img = pil_img.convert("L")
        arr_X[i] = np.array(resize_image(pil_img, size, square_pad=square_pad), dtype=np.uint8)
        arr_y[i] = item["label"]
    return arr_X, arr_y


class PlanktonArrayDataset(Dataset):
    """Dataset berbasis array uint8 yang menormalisasi piksel ke [0, 1] saat __getitem__."""

    def __init__(self, images_uint8: np.ndarray, labels: np.ndarray):
        self.images = images_uint8
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = torch.from_numpy(self.images[idx]).float().div_(255.0).unsqueeze(0)
        lbl = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, lbl


class FastTensorLoader:
    """
    Loader berkecepatan tinggi berbasis tensor uint8 (hemat RAM/VRAM ~232 MB untuk 56.700x64x64).
    Menghilangkan bottleneck Python DataLoader per-sampel di Windows & transfer CPU->GPU berulang,
    dengan pengacakan deterministik menggunakan torch.Generator.
    """

    def __init__(self, images_uint8: np.ndarray, labels: np.ndarray, batch_size: int,
                 shuffle: bool = False, device=None, seed: int = 13):
        self.device = device if device is not None else torch.device("cpu")
        self.images = torch.from_numpy(images_uint8).to(self.device)
        self.labels = torch.from_numpy(labels).long().to(self.device)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.dataset = self.labels  # agar len(loader.dataset) tetap kompatibel
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

    def __len__(self):
        return (len(self.labels) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.labels)
        if self.shuffle:
            perm = torch.randperm(n, generator=self.generator).to(self.device)
            imgs = self.images[perm]
            lbls = self.labels[perm]
        else:
            imgs = self.images
            lbls = self.labels

        for start in range(0, n, self.batch_size):
            xb = imgs[start : start + self.batch_size].float().div_(255.0).unsqueeze(1)
            yb = lbls[start : start + self.batch_size]
            yield xb, yb


def create_dataloaders(train_pair, val_pair, test_pair, batch_size: int = 16, seed: int = 13, device=None):
    """Buat DataLoader cepat & deterministik untuk train/val/test."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = FastTensorLoader(
        train_pair[0], train_pair[1], batch_size=batch_size, shuffle=True, device=device, seed=seed
    )
    val_loader = FastTensorLoader(
        val_pair[0], val_pair[1], batch_size=max(batch_size, 64), shuffle=False, device=device, seed=seed
    )
    test_loader = FastTensorLoader(
        test_pair[0], test_pair[1], batch_size=max(batch_size, 64), shuffle=False, device=device, seed=seed
    )

    print(f"Train samples      : {len(train_loader.dataset):,} ({len(train_loader)} batches/epoch) [device={device}]")
    print(f"Val samples        : {len(val_loader.dataset):,}")
    print(f"Test samples       : {len(test_loader.dataset):,}")
    return train_loader, val_loader, test_loader
