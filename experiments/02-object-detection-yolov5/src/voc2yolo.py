"""Task 1: convert VOC2007 XML annotations into YOLO label files.

A VOC annotation stores a box as (xmin, ymin, xmax, ymax) in absolute pixels,
while YOLO stores (x_center, y_center, w, h) normalised by the image size.
This script converts the train / val splits, writes one label txt file per
image and writes the image-path txt files that VOC.yaml refers to.

Run:  python voc2yolo.py --voc-root <folder that contains VOCdevkit>
"""

import argparse
import os
import xml.etree.ElementTree as ET

# Class names of VOC2007; the index inside this list is the YOLO class id
classes = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
           "cat", "chair", "cow", "diningtable", "dog", "horse", "person",
           "motorbike", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]

# Root of the data set: the folder that contains VOCdevkit
wd = os.getcwd()


def convert(size, box):
    """Normalise a VOC box into the YOLO centre / width / height format.

    size: (image_width, image_height)
    box:  (xmin, xmax, ymin, ymax), the order used by the task book skeleton:
          box[0], box[2] are the top-left corner and box[1], box[3] are the
          bottom-right corner of the object.
    return: (x, y, w, h), every value normalised into [0, 1].
    """
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    # Centre of the box. The printed skeleton subtracts one pixel here
    # (x = (box[0] + box[1]) / 2.0 - 1); that legacy offset is a known
    # off-by-one of the original conversion script, so it is dropped.
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)


def convert_annotation(image_id, label_dir):
    """Convert a single XML annotation into one YOLO label file."""
    in_file = open(os.path.join(wd, 'VOCdevkit/VOC2007/Annotations/%s.xml' % image_id),
                   encoding='utf-8')
    out_file = open(os.path.join(label_dir, '%s.txt' % image_id), 'w')
    root = ET.parse(in_file).getroot()

    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    for obj in root.iter('object'):
        difficult = obj.find('difficult').text
        cls = obj.find('name').text
        if cls not in classes or int(difficult) == 1:
            continue  # skip unknown classes and difficult objects
        cls_id = classes.index(cls)
        xmlbox = obj.find('bndbox')
        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
             float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
        bb = convert((w, h), b)
        out_file.write(str(cls_id) + " " + " ".join(['%.6f' % a for a in bb]) + '\n')

    in_file.close()
    out_file.close()


def main():
    global wd

    parser = argparse.ArgumentParser(
        description='Convert VOC2007 annotations to YOLO labels (task 1)')
    parser.add_argument('--voc-root', default=wd,
                        help='folder that contains VOCdevkit')
    parser.add_argument('--sets', nargs='+', default=['train', 'val'],
                        help='splits to convert, e.g. train val trainval test')
    args = parser.parse_args()

    wd = os.path.abspath(args.voc_root)

    voc_dir = os.path.join(wd, 'VOCdevkit', 'VOC2007')
    label_dir = os.path.join(voc_dir, 'labels')
    os.makedirs(label_dir, exist_ok=True)

    for image_set in args.sets:
        ids = open(os.path.join(voc_dir, 'ImageSets/Main/%s.txt' % image_set)) \
            .read().strip().split()
        # image-path txt file consumed by VOC.yaml
        list_file = open(os.path.join(voc_dir, '%s.txt' % image_set), 'w')
        for image_id in ids:
            list_file.write('%s\n' % os.path.join(voc_dir, 'JPEGImages', '%s.jpg' % image_id))
            convert_annotation(image_id, label_dir)
        list_file.close()
        print('[%s] %d images converted' % (image_set, len(ids)))


if __name__ == '__main__':
    main()
