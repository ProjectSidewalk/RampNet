"""The crop model's training set, shared by both of its ``train.py`` scripts.

Moved here unchanged from the two scripts, which held identical copies, plus ``label_version``
(rampnet/stage1_labels.py). A crop's marks are in its file name: ``<id>_-_<x>_<y>_-_<x>_<y>.jpg``,
in pixels of the stored crop.

    ds = KeypointDataset("dataset_1/train", transform=transform, apply_horizontal_flip=True)
    image, target_heatmap, marks = ds[0]
"""
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

from rampnet.stage1_labels import label_version as resolve_label_version
from rampnet.stage1_labels import rescale_point


def generate_heatmap(keypoint, heatmap_size, image_target_dims, sigma=12, label_version=1):
    """A Gaussian at ``keypoint`` (x, y in model-input px). Sizes are ``(height, width)``."""
    if resolve_label_version(label_version) == 2:
        x, y = rescale_point(keypoint, image_target_dims[::-1], heatmap_size[::-1])
    else:
        scale_x = heatmap_size[1] / image_target_dims[1]
        scale_y = heatmap_size[0] / image_target_dims[0]
        x = keypoint[0] * scale_x
        y = keypoint[1] * scale_y

    height, width = heatmap_size
    xv, yv = np.meshgrid(np.arange(width), np.arange(height))
    heatmap = np.exp(-((xv - x)**2 + (yv - y)**2) / (2 * sigma**2))
    return torch.tensor(heatmap, dtype=torch.float32)


class KeypointDataset(Dataset):
    def __init__(self, root_dir, transform=None, heatmap_size=(256, 88),
                 image_target_dims=(1024, 352), sigma=12,
                 apply_horizontal_flip=False, max_keypoints=20, label_version=None):
        self.root_dir = root_dir
        self.base_transform = transform
        self.heatmap_size = heatmap_size
        self.image_target_dims = image_target_dims
        self.sigma = sigma
        self.files = [f for f in os.listdir(root_dir) if f.endswith('.jpg')]
        self.apply_horizontal_flip = apply_horizontal_flip
        self.max_keypoints = max_keypoints
        self.label_version = resolve_label_version(label_version)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_name = self.files[idx]
        img_path = os.path.join(self.root_dir, file_name)
        image_pil = Image.open(img_path).convert('RGB')

        parsed_adj_keypoints = []
        parts = file_name.split('_-_')
        for part in parts[1:]:
            part = part.replace(".jpg", "")
            if "_" not in part:
                continue
            kp_str = part.split('_')
            orig_x = float(kp_str[0])
            orig_y = float(kp_str[1])
            if self.label_version == 2:
                adj_x, adj_y = rescale_point((orig_x, orig_y), image_pil.size,
                                             self.image_target_dims[::-1])
            else:
                adj_x = orig_x * 0.5
                adj_y = orig_y * 0.5
            parsed_adj_keypoints.append([adj_x, adj_y])

        if self.apply_horizontal_flip and random.random() < 0.5:
            image_pil = F.hflip(image_pil)
            img_target_width_for_kp_flip = self.image_target_dims[1]
            for kp in parsed_adj_keypoints:
                kp[0] = img_target_width_for_kp_flip - 1 - kp[0]

        image_tensor = image_pil
        if self.base_transform:
            image_tensor = self.base_transform(image_pil)

        target_heatmap_combined = torch.zeros(self.heatmap_size, dtype=torch.float32)

        if parsed_adj_keypoints:
            individual_heatmaps = []
            for adj_x, adj_y in parsed_adj_keypoints:
                heatmap_part = generate_heatmap((adj_x, adj_y), self.heatmap_size,
                                                self.image_target_dims, self.sigma,
                                                self.label_version)
                individual_heatmaps.append(heatmap_part)

            if individual_heatmaps:
                stacked_heatmaps = torch.stack(individual_heatmaps, dim=0)
                target_heatmap_combined = torch.max(stacked_heatmaps, dim=0)[0]

        target_heatmap_combined = target_heatmap_combined.unsqueeze(0)

        output_keypoints_for_return = parsed_adj_keypoints[:]
        while len(output_keypoints_for_return) < self.max_keypoints:
            output_keypoints_for_return.append([-1, -1])

        output_keypoints_for_return = output_keypoints_for_return[:self.max_keypoints]
        output_keypoints_tensor = torch.tensor(output_keypoints_for_return, dtype=torch.float32)

        return image_tensor, target_heatmap_combined, output_keypoints_tensor
