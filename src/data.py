"""SAR I/Q dataset loading shared by train.py, test.py, and the analysis notebooks."""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from src.paths import data_dir

# I/Q normalization range per dataset: values are mapped from [min, max] to [0, 1]
DATASET_RANGES = {
    "nga": (-5000.0, 5000.0),
    "sandia": (-500.0, 500.0),
}


def dataset_range(dataset):
    if dataset not in DATASET_RANGES:
        raise ValueError("Unknown dataset structure. Please check the data_path.")
    return DATASET_RANGES[dataset]


class Dataset(torch.utils.data.Dataset):
    def __init__(self, dataset, split, pol, transform, arch=None):
        self.data_dir = data_dir(dataset, split, pol)
        self.min_val, self.max_val = dataset_range(dataset)

        self.dataset_list = [f for f in os.listdir(self.data_dir) if os.path.isfile(os.path.join(self.data_dir, f))]
        self.transform = transform
        self.arch = arch

    def __len__(self):
        return len(self.dataset_list)

    def __getitem__(self, idx):
        image_path = os.path.join(self.data_dir, self.dataset_list[idx])
        # W x H x C
        img_np = np.load(image_path).astype(np.float32)

        # C x W x H
        img_np = np.stack([img_np[:,:,0], img_np[:,:,1]], axis=0)
        if self.arch == "AHT":
            zeros = np.zeros((1, img_np.shape[1], img_np.shape[2]))
            img_np = np.concatenate([img_np, zeros], axis=0)

        img = torch.tensor(img_np, dtype=torch.float32)
        img = (img - self.min_val) / (self.max_val - self.min_val)

        if self.transform:
            img = self.transform(img)

        return img


def load_image(filepath: str, min_val: float = -5000.0, max_val: float = 5000.0, arch=None):
    # W x H x C
    img_np = np.load(filepath).astype(np.float32)

    # C x W x H
    img_np = np.stack([img_np[:,:,0], img_np[:,:,1]], axis=0)
    if arch == "AHT":
        zeros = np.zeros((1, img_np.shape[1], img_np.shape[2]))
        img_np = np.concatenate([img_np, zeros], axis=0)

    img = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0)
    img = (img - min_val) / (max_val - min_val)

    return img


def load_image_nitf(filepath: str, min_val: float = -5000.0, max_val: float = 5000.0):
    """One-off converter: reads a NITF, writes a padded .npy next to it, then exits."""
    import sarpy.io.general.nitf as nitf

    sar_data         = nitf.NITFReader(filepath)
    sar_image        = sar_data.read_raw()
    with open(filepath, "rb") as f:
        sar_header   = f.read(sar_data.nitf_details.img_segment_offsets[0])
        f.seek(sar_data.nitf_details.des_subheader_offsets[0])
        sar_metadata = f.read()

    sar_image        = np.clip(sar_image, min_val, max_val)
    sar_image        = torch.tensor(sar_image).permute(2, 0, 1)

    c, h, w = sar_image.shape
    ps = 128

    # Calculate padding required along each dimension
    pad_y = (ps - (h % ps)) % ps
    pad_x = (ps - (w % ps)) % ps

    # Pad the image using reflection (mirror) padding
    padding = (0, pad_x, 0, pad_y)  # (left, right, top, bottom)
    gt_sar = F.pad(sar_image, padding, mode='reflect').permute(1, 2, 0)

    print(f"SHAPE: {gt_sar.shape}, MIN: {gt_sar.min()}, MAX: {gt_sar.max()}")

    # Export as .npy
    np.save(filepath.replace(".nitf", ".npy"), gt_sar.numpy())
    sys.exit()

    return gt_sar.unsqueeze(0)


def pad(x, p=2 ** 6):
    h, w = x.size(2), x.size(3)
    H = (h + p - 1) // p * p
    W = (w + p - 1) // p * p
    padding_left = (W - w) // 2
    padding_right = W - w - padding_left
    padding_top = (H - h) // 2
    padding_bottom = H - h - padding_top
    return F.pad(
        x,
        (padding_left, padding_right, padding_top, padding_bottom),
        mode="constant",
        value=0,
    )


def crop(x, size):
    H, W = x.size(2), x.size(3)
    h, w = size
    padding_left = (W - w) // 2
    padding_right = W - w - padding_left
    padding_top = (H - h) // 2
    padding_bottom = H - h - padding_top
    return F.pad(
        x,
        (-padding_left, -padding_right, -padding_top, -padding_bottom),
        mode="constant",
        value=0,
    )


def pad_to_multiple(img, k=64):
    if isinstance(img, torch.Tensor):
        # Tensor shape: (C, H, W)
        _, h, w = img.shape
        new_w = (w + k - 1) // k * k
        new_h = (h + k - 1) // k * k
        pad_w = new_w - w
        pad_h = new_h - h
        return torch.nn.functional.pad(img, 
            (0, pad_w, 0, pad_h), # left, right, top, bottom
            mode="reflect"
        )
    else:
        w, h = img.size
        new_w = (w + k - 1) // k * k
        new_h = (h + k - 1) // k * k
        pad_w = new_w - w
        pad_h = new_h - h
        return transforms.functional.pad(img,
            (0, 0, pad_w, pad_h),  # left, top, right, bottom
            padding_mode="reflect"
        )
