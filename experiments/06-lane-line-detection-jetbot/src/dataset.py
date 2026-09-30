"""XYDataset: read track images together with their (x, y) ground-truth point.

The folder layout is the one produced by gt_making.py:

    xy_dataset/
        000000.jpg
        000001.jpg
        ...
        xy_dataset.csv      # lines of: image, x, y

Every item is a normalised image tensor (the same preprocessing as the
pretrained ResNet backbone expects) plus a float tensor holding the target
point in original image pixel coordinates.
"""

import csv
import glob
import os
import random

import torch
import torchvision
from PIL import Image


class XYDataset(torch.utils.data.Dataset):
    """Images and their annotated target point, with an optional random flip."""

    def __init__(self, root_dir, random_hflips=False, transform=None):
        self.root_dir = root_dir
        self.random_hflips = random_hflips
        self.image_paths = sorted(glob.glob(os.path.join(root_dir, '*.jpg')) +
                                  glob.glob(os.path.join(root_dir, '*.png')))
        if not self.image_paths:
            raise RuntimeError('no images found in {}'.format(root_dir))
        self.annotations = self._load_annotations()
        self.transform = transform or torchvision.transforms.Compose([
            torchvision.transforms.ColorJitter(0.3, 0.3, 0.3, 0.3),
            torchvision.transforms.Resize((224, 224)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def _load_annotations(self):
        """Read the csv that stores the ground-truth point of every image."""
        candidates = [
            os.path.join(self.root_dir, 'xy_dataset.csv'),
            os.path.join(self.root_dir, 'annotations.csv'),
            os.path.join(os.path.dirname(self.root_dir.rstrip('/\\')),
                         os.path.basename(self.root_dir.rstrip('/\\')) + '.csv'),
        ]
        csv_path = next((p for p in candidates if os.path.isfile(p)), None)
        if csv_path is None:
            raise RuntimeError('no annotation csv found for {}'.format(self.root_dir))

        annotations = {}
        with open(csv_path, 'r') as handle:
            for row in csv.reader(handle):
                if len(row) < 3:
                    continue
                try:
                    annotations[row[0]] = (float(row[1]), float(row[2]))
                except ValueError:
                    continue  # header row
        return annotations

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        name = os.path.basename(image_path)
        image = Image.open(image_path).convert('RGB')
        x, y = self.annotations[name]

        if self.random_hflips and random.random() < 0.5:
            width = image.size[0]
            image = torchvision.transforms.functional.hflip(image)
            x = width - x  # mirror the target point as well

        image = self.transform(image)
        return image, torch.tensor([x, y], dtype=torch.float32)


if __name__ == '__main__':
    dataset = XYDataset('./dataset/xy_dataset')
    print('{} images with ground-truth points'.format(len(dataset)))
    print(dataset[0][0].shape, dataset[0][1])
