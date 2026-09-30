"""Task 1: collect camera images of the race track.

The pan/tilt servo is driven first so that the camera looks down at the floor
in front of the car.  The live camera stream is then displayed in a window and
a single key press saves the current frame as training data.

Usage:
    python dataset_collecting.py --output-dir ./dataset/xy_dataset
"""

import argparse
import os
import time

import cv2
import numpy as np

try:
    from servoserial import ServoSerial
except ImportError:  # only importable on the JetBot itself
    ServoSerial = None

try:
    from jetbot import Camera
except ImportError:  # fall back to a plain USB camera on a laptop
    Camera = None


class CameraStream:
    """Small wrapper: JetBot camera when available, else cv2.VideoCapture."""

    def __init__(self, width, height):
        if Camera is not None:
            self._camera = Camera.instance(width=width, height=height, fps=30)
            time.sleep(2.0)  # let the camera settle before the first frame
        else:
            self._camera = cv2.VideoCapture(0)
            self._camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):
        if Camera is not None:
            return np.array(self._camera.value)
        ok, frame = self._camera.read()
        return frame if ok else None


def set_camera_pose(tilt, pan):
    """Point the camera at the floor with the pan/tilt servo."""
    if ServoSerial is None:
        print('servoserial not available, skipping servo setup')
        return
    servo_device = ServoSerial()
    # Channel 1 is the tilt servo, channel 2 is the pan servo.
    # 90 degrees makes the camera look straight down at the floor.
    servo_device.Servo_serial_double_control(1, tilt, 2, pan)
    time.sleep(1.0)


def parse_args():
    parser = argparse.ArgumentParser(description='Collect track images with the car camera')
    parser.add_argument('--output-dir', default='./dataset/xy_dataset', help='where the frames are saved')
    parser.add_argument('--width', type=int, default=224)
    parser.add_argument('--height', type=int, default=224)
    parser.add_argument('--tilt', type=int, default=90, help='tilt servo angle (channel 1)')
    parser.add_argument('--pan', type=int, default=90, help='pan servo angle (channel 2)')
    parser.add_argument('--no-servo', action='store_true', help='do not touch the servo')
    parser.add_argument('--window-name', default='dataset collecting')
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if not args.no_servo:
        set_camera_pose(args.tilt, args.pan)

    stream = CameraStream(args.width, args.height)

    # continue numbering after frames that were saved in an earlier run
    count = len([f for f in os.listdir(args.output_dir) if f.endswith('.jpg')])
    print("Press SPACE (or 's') to save a frame, 'q' to quit.")
    cv2.namedWindow(args.window_name)
    try:
        while True:
            frame = stream.read()
            if frame is None:
                continue
            cv2.imshow(args.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key in (ord(' '), ord('s')):
                path = os.path.join(args.output_dir, '{:06d}.jpg'.format(count))
                cv2.imwrite(path, frame)
                print('saved {}'.format(path))
                count += 1
    finally:
        cv2.destroyAllWindows()
    print('{} images in {}'.format(count, args.output_dir))


if __name__ == '__main__':
    main()
