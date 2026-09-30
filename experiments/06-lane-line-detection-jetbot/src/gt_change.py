"""Re-edit ground-truth points that were already annotated by gt_making.py.

Only the images that already have an annotation are shown.  A mouse
double-click moves the green ground-truth point to a new pixel, SPACE accepts
the point and goes on, 'q' quits and writes the updated CSV back to SAVE_DIR.

Usage:
    python gt_change.py --image-dir ./dataset/xy_dataset --save-dir ./dataset/xy_dataset
"""

import argparse
import csv
import os

import cv2

SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', 'xy_dataset')
CSV_NAME = 'xy_dataset.csv'

current = {'point': None, 'scale': 1.0}


def on_mouse(event, x, y, flags, param):
    """Take a double-clicked pixel as the new ground truth."""
    if event == cv2.EVENT_LBUTTONDBLCLK:
        scale = current['scale']
        current['point'] = (int(x / scale), int(y / scale))


def load_annotations(csv_path):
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


def save_annotations(csv_path, annotations):
    with open(csv_path, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['image', 'x', 'y'])
        for name in sorted(annotations):
            x, y = annotations[name]
            writer.writerow([name, int(round(x)), int(round(y))])


def parse_args():
    parser = argparse.ArgumentParser(description='Correct existing ground-truth points')
    parser.add_argument('--image-dir', default='./dataset/xy_dataset', help='folder with the collected images')
    parser.add_argument('--save-dir', default=SAVE_DIR)
    parser.add_argument('--display-width', type=int, default=640)
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    csv_path = os.path.join(args.save_dir, CSV_NAME)
    if not os.path.isfile(csv_path):
        print('no annotation file found at {}'.format(csv_path))
        return

    annotations = load_annotations(csv_path)
    names = sorted(annotations)
    cv2.namedWindow('gt_change')
    cv2.setMouseCallback('gt_change', on_mouse)

    index = 0
    print("double-click = move the point, SPACE = keep and continue, 'q' = quit and save")
    while 0 <= index < len(names):
        name = names[index]
        path = os.path.join(args.image_dir, name)
        frame = cv2.imread(path)
        if frame is None:
            print('missing image {}'.format(path))
            index += 1
            continue

        current['point'] = annotations[name]
        scale = args.display_width / float(frame.shape[1])
        current['scale'] = scale
        view = cv2.resize(frame, (args.display_width, int(frame.shape[0] * scale)))
        old_point = annotations[name]
        cv2.circle(view, (int(old_point[0] * scale), int(old_point[1] * scale)), 6, (0, 255, 0), -1)
        if current['point'] != old_point:
            cv2.circle(view, (int(current['point'][0] * scale), int(current['point'][1] * scale)),
                       6, (0, 0, 255), -1)
        cv2.putText(view, '{}/{}  {}'.format(index + 1, len(names), name),
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.imshow('gt_change', view)

        key = cv2.waitKey(0) & 0xFF
        annotations[name] = current['point']
        if key == ord('q'):
            break
        index += 1

    cv2.destroyAllWindows()
    save_annotations(csv_path, annotations)
    print('{} annotations updated in {}'.format(len(annotations), csv_path))


if __name__ == '__main__':
    main()
