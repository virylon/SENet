import os
import torch
import scipy.io
import numpy as np
from os import listdir
from os.path import splitext
from torch.utils.data import Dataset, ConcatDataset
from scipy.ndimage import zoom
import random

def get_d4_symmetry(image, label, edge):
    k = np.random.randint(0, 4)
    if k > 0:
        image = np.rot90(image, k, axes=(0, 1))
        label = np.rot90(label, k, axes=(0, 1))
        edge = np.rot90(edge, k, axes=(0, 1))
    flip_type = np.random.randint(0, 3)
    if flip_type == 0:
        image = np.flip(image, axis=1)
        label = np.flip(label, axis=1)
        edge = np.flip(edge, axis=1)
    elif flip_type == 1:
        image = np.flip(image, axis=0)
        label = np.flip(label, axis=0)
        edge = np.flip(edge, axis=0)
    return image.copy(), label.copy(), edge.copy()

class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label, edge = sample["image"], sample["mask"], sample["edge"]
        if len(label.shape) == 2:
            label = np.expand_dims(label, axis=2)
        if len(edge.shape) == 2:
            edge = np.expand_dims(edge, axis=2)
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=2)
        image, label, edge = get_d4_symmetry(image, label, edge)
        if random.random() < 0.5:
            scale = random.uniform(0.8, 1.2)
            h, w = image.shape[:2]
            new_h, new_w = int(h * scale), int(w * scale)
            image = zoom(image, (new_h / h, new_w / w, 1), order=1)
            label = zoom(label, (new_h / h, new_w / w, 1), order=0)
            edge = zoom(edge, (new_h / h, new_w / w, 1), order=0)
            if new_h > h:
                sy = (new_h - h) // 2
                sx = (new_w - w) // 2
                image = image[sy : sy + h, sx : sx + w]
                label = label[sy : sy + h, sx : sx + w]
                edge = edge[sy : sy + h, sx : sx + w]
            elif new_h < h:
                pad_y = (h - new_h) // 2
                pad_x = (w - new_w) // 2
                image = np.pad(
                    image,
                    ((pad_y, h - new_h - pad_y), (pad_x, w - new_w - pad_x), (0, 0)),
                    mode="reflect",
                )
                label = np.pad(
                    label,
                    ((pad_y, h - new_h - pad_y), (pad_x, w - new_w - pad_x), (0, 0)),
                    mode="constant",
                )
                edge = np.pad(
                    edge,
                    ((pad_y, h - new_h - pad_y), (pad_x, w - new_w - pad_x), (0, 0)),
                    mode="constant",
                )
        if random.random() < 0.3:
            noise = np.random.normal(0, 0.02, image.shape).astype(np.float32)
            image = image + noise
        x, y, c = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(
                image, (self.output_size[0] / x, self.output_size[1] / y, 1), order=1
            )
            label = zoom(
                label, (self.output_size[0] / x, self.output_size[1] / y, 1), order=0
            )
            edge = zoom(
                edge, (self.output_size[0] / x, self.output_size[1] / y, 1), order=0
            )
        return image, label, edge

class BasicDataset(Dataset):
    def __init__(self, patch_dir, transform=None):
        self.patch_dir = patch_dir
        self.transform = transform
        self.ids = [
            splitext(file)[0] for file in listdir(patch_dir) if not file.startswith(".")
        ]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        idx = self.ids[i]
        mat_path = os.path.join(self.patch_dir, idx + ".mat")
        mat = scipy.io.loadmat(mat_path)
        image = mat["image"].astype(np.float32)
        mask = mat["mask"].astype(np.float32)
        edge_key = "edge_soft" if "edge_soft" in mat else "edge"
        edge = mat[edge_key].astype(np.float32)
        if self.transform:
            sample = {"image": image, "mask": mask, "edge": edge}
            image, mask, edge = self.transform(sample)
        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(mask).float()
        edge = torch.from_numpy(edge).float()
        if image.ndim == 3:
            image = image.permute(2, 0, 1)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        elif mask.ndim == 3:
            mask = mask.permute(2, 0, 1)
        if edge.ndim == 2:
            edge = edge.unsqueeze(0)
        elif edge.ndim == 3:
            edge = edge.permute(2, 0, 1)
        return {"image": image, "mask": mask, "edge": edge}

def GetMixedDataset(dirs_list, transform=None):
    datasets = []
    for d in dirs_list:
        if os.path.exists(d):
            datasets.append(BasicDataset(d, transform=transform))
    return ConcatDataset(datasets)
