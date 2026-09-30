"""Task 8: inference core of detect.py.

Pipeline: letterbox resize + pad -> numpy to tensor -> /255 normalisation ->
model forward -> non-maximum suppression -> xywh to xyxy -> draw and save.

`letterbox`, `scale_coords` and `non_max_suppression` are the helpers of the
course YOLOv5 repository (utils/datasets.py and utils/general.py), and
`attempt_load` comes from models/experimental.py.

Run:  python detect_infer.py --weights runs/train/exp/weights/best.pt \
          --source data/images --imgsz 640 --conf-thres 0.25 --device 0
"""

import argparse
import os

import cv2
import numpy as np
import torch

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression, scale_coords


def draw_box(img, box, label, color=(0, 255, 0), thickness=2):
    """Draw one xyxy box and its label on a BGR image, in place."""
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw + 2, y1), color, -1)
    cv2.putText(img, label, (x1 + 1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 0), 1)


def preprocess(img0, img_size, device, half):
    """Turn the original BGR image into a normalised (1, 3, H, W) tensor."""
    # img is the resized + padded image
    img = letterbox(img0, img_size, stride=32, auto=False)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, HWC to CHW
    img = np.ascontiguousarray(img)
    # numpy to tensor, and copy the tensor onto the computing device
    img = torch.from_numpy(img).to(device)
    img = img.half() if half else img.float()  # uint8 to fp16 / fp32
    # Normalise the pixel values 0 - 255 to 0.0 - 1.0
    img = img / 255.0
    if len(img.shape) == 3:
        img = img[None]  # expand for batch dim
    return img


def main():
    parser = argparse.ArgumentParser(description='YOLOv5 inference (task 8)')
    parser.add_argument('--weights', default='runs/train/exp/weights/best.pt')
    parser.add_argument('--source', default='data/images', help='image file or folder')
    parser.add_argument('--imgsz', '--img-size', type=int, default=640, dest='imgsz')
    parser.add_argument('--conf-thres', type=float, default=0.25)
    parser.add_argument('--iou-thres', type=float, default=0.45)
    parser.add_argument('--device', default='0', help='cuda device, e.g. 0, or cpu')
    parser.add_argument('--classes', nargs='+', type=int, default=None,
                        help='keep only these class ids')
    parser.add_argument('--agnostic-nms', action='store_true')
    parser.add_argument('--max-det', type=int, default=1000)
    parser.add_argument('--augment', action='store_true')
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--project', default='runs/detect')
    parser.add_argument('--name', default='exp')
    parser.add_argument('--nosave', action='store_true')
    opt = parser.parse_args()

    device = torch.device('cuda:0' if opt.device != 'cpu' and torch.cuda.is_available()
                          else 'cpu')
    half = device.type != 'cpu'

    model = attempt_load(opt.weights, map_location=device)
    names = model.module.names if hasattr(model, 'module') else model.names
    if half:
        model.half()
    model.eval()

    save_dir = os.path.join(opt.project, opt.name)
    os.makedirs(save_dir, exist_ok=True)
    sources = [opt.source] if os.path.isfile(opt.source) else \
        [os.path.join(opt.source, f) for f in sorted(os.listdir(opt.source))]

    for path in sources:
        img0 = cv2.imread(path)  # BGR, original resolution
        img = preprocess(img0, opt.imgsz, device, half)

        # Inference: pred is (1, num_boxes, 5 + nc) with boxes in xywh
        pred = model(img, augment=opt.augment, visualize=opt.visualize)[0]

        # NMS: a list of tensors, one per image, shaped (num_boxes, 6) and
        # holding xyxy + confidence + class
        pred = non_max_suppression(pred, opt.conf_thres, opt.iou_thres, opt.classes,
                                   opt.agnostic_nms, max_det=opt.max_det)

        for det in pred:
            if len(det):
                # Map the boxes from the padded image back to the original
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape).round()
                for *xyxy, conf, cls in reversed(det):
                    c = int(cls)
                    label = '%s %.2f' % (names[c] if names else c, conf)
                    draw_box(img0, xyxy, label)
                print('%s: %d objects' % (os.path.basename(path), len(det)))
        if not opt.nosave:
            out = os.path.join(save_dir, os.path.basename(path))
            cv2.imwrite(out, img0)
            print('saved %s' % out)


if __name__ == '__main__':
    main()
