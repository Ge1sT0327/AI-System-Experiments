"""Task 6: run the trained network over the whole dataset and draw the result.

The ground-truth point is drawn in GREEN, the prediction of the network in RED.
The annotated images are written into ./demo_output and the mean absolute error
of the target point is printed (the experiment score is 1 / MAE).

Usage:
    python demo.py --root-path ./dataset/xy_dataset --model ./model/best_road_following_model.pth
"""

import argparse
import csv
import glob
import os
import time

import matplotlib.pyplot as plt
import torch
import torchvision
from PIL import Image

# path of the dataset that should be verified
root_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', 'xy_dataset')
default_model = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model',
                             'best_road_following_model.pth')

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_model(model_path):
    model = torchvision.models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(512, 2)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model = model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


def preprocess(image):
    """Same preprocessing as during training."""
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((224, 224)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(MEAN, STD),
    ])
    return transform(image).unsqueeze(0)


def parse_args():
    parser = argparse.ArgumentParser(description='Visualise ground truth and prediction')
    parser.add_argument('--root-path', default=root_path, help='annotated dataset folder')
    parser.add_argument('--model', default=default_model)
    parser.add_argument('--output-dir', default='./demo_output')
    parser.add_argument('--limit', type=int, default=0, help='only show the first N images (0 = all)')
    return parser.parse_args()


def main():
    args = parse_args()
    model = load_model(args.model)
    os.makedirs(args.output_dir, exist_ok=True)

    csv_path = os.path.join(args.root_path, 'xy_dataset.csv')
    annotations = {}
    with open(csv_path, 'r') as handle:
        for row in csv.reader(handle):
            if len(row) >= 3:
                try:
                    annotations[row[0]] = (float(row[1]), float(row[2]))
                except ValueError:
                    continue

    paths = sorted(glob.glob(os.path.join(args.root_path, '*.jpg')) +
                   glob.glob(os.path.join(args.root_path, '*.png')))
    if args.limit:
        paths = paths[:args.limit]

    errors, count = 0.0, 0
    for path in paths:
        name = os.path.basename(path)
        if name not in annotations:
            continue
        image = Image.open(path).convert('RGB')
        gt_x, gt_y = annotations[name]

        start = time.time()
        with torch.no_grad():
            tensor = preprocess(image)
            if torch.cuda.is_available():
                tensor = tensor.cuda()
            output = model(tensor).cpu().numpy().flatten()
        print('{}  inference {:.3f}s'.format(name, time.time() - start))

        pred_x, pred_y = float(output[0]), float(output[1])
        errors += abs(pred_x - gt_x) + abs(pred_y - gt_y)
        count += 2

        plt.figure(figsize=(6, 6))
        plt.imshow(image)
        plt.plot(gt_x, gt_y, 'go', markersize=12, label='ground truth')
        plt.plot(pred_x, pred_y, 'ro', markersize=12, label='prediction')
        plt.legend()
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, name))
        plt.close()

    mae = errors / max(count, 1)
    print('mean absolute error {:.2f} px, score 1/MAE = {:.4f}'.format(mae, 1.0 / max(mae, 1e-6)))


if __name__ == '__main__':
    main()
