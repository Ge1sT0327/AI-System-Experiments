"""Task 3: annotate the ground-truth target point on every collected image.

The window shows one image at a time.  A mouse double-click on the lane marks
that pixel as the ground truth (the place where the car should be driving),
SPACE goes to the next image and 'q' quits.  Results are written into SAVE_DIR
as a CSV file (image, x, y) so that XYDataset can read them back.

Usage:
    python gt_making.py --image-dir ./dataset/xy_dataset --save-dir ./dataset/xy_dataset
"""

import argparse
import csv
import glob
import os

import cv2

# Directory where the annotation result is stored.  Change it to your own path;
# it is created automatically when it does not exist yet.
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', 'xy_dataset')
CSV_NAME = 'xy_dataset.csv'

current = {'point': None, 'scale': 1.0}


def on_mouse(event, x, y, flags, param):
    """Record a double-clicked pixel in original image coordinates."""
    if event == cv2.EVENT_LBUTTONDBLCLK:
        scale = current['scale']
        current['point'] = (int(x / scale), int(y / scale))


def load_annotations(csv_path):
    annotations = {}
    if not os.path.isfile(csv_path):
        return annotations
    with open(csv_path, 'r') as handle:
        for row in csv.reader(handle):
            if len(row) < 3:
                continue
            try:
                annotations[row[0]] = (float(row[1]), float(row[2]))
            except ValueError:
                continue  # header row
    return annotations


def save_annotations(csv_path, annotations):
    with open(csv_path, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['image', 'x', 'y'])
        for name in sorted(annotations):
            x, y = annotations[name]
            writer.writerow([name, int(round(x)), int(round(y))])


def draw(frame, point):
    if point is not None:
        cv2.circle(frame, (int(point[0]), int(point[1])), 6, (0, 255, 0), -1)
    return frame


def parse_args():
    parser = argparse.ArgumentParser(description='Mark the ground-truth target point')
    parser.add_argument('--image-dir', default='./dataset/xy_dataset', help='folder with the collected images')
    parser.add_argument('--save-dir', default=SAVE_DIR)
    parser.add_argument('--display-width', type=int, default=640)
    parser.add_argument('--start-index', type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    # make sure the folder that receives the annotation exists
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    csv_path = os.path.join(args.save_dir, CSV_NAME)

    paths = sorted(glob.glob(os.path.join(args.image_dir, '*.jpg')) +
                   glob.glob(os.path.join(args.image_dir, '*.png')))
    if not paths:
        print('no images found in {}'.format(args.image_dir))
        return

    annotations = load_annotations(csv_path)
    cv2.namedWindow('gt_making')
    cv2.setMouseCallback('gt_making', on_mouse)

    index = args.start_index
    print("double-click = set point, SPACE = next, 'd' = delete, 'q' = quit and save")
    while 0 <= index < len(paths):
        path = paths[index]
        name = os.path.basename(path)
        frame = cv2.imread(path)
        if frame is None:
            index += 1
            continue
        if name in annotations:
            current['point'] = annotations[name]
        else:
            current['point'] = None

        scale = args.display_width / float(frame.shape[1])
        current['scale'] = scale
        view = cv2.resize(frame, (args.display_width, int(frame.shape[0] * scale)))
        draw(view, current['point'])
        cv2.putText(view, '{}/{}  {}'.format(index + 1, len(paths), name),
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.imshow('gt_making', view)

        key = cv2.waitKey(0) & 0xFF
        if current['point'] is not None:
            annotations[name] = current['point']
        if key == ord('q'):
            break
        if key == ord('d'):
            annotations.pop(name, None)
            continue
        index += 1

    cv2.destroyAllWindows()
    save_annotations(csv_path, annotations)
    print('{} annotated images written to {}'.format(len(annotations), csv_path))


if __name__ == '__main__':
    main()
