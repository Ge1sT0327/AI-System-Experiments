# Task 4 - extract the 21 MediaPipe hand keypoints of every gesture image.
# Runs on a normal PC (or on JetBot). Input: the "dataset" folder that was
# unzipped from dataset.zip. Output: data.csv used by task 5.
import csv
import os

import cv2
import mediapipe as mp

DATASET_DIR = "dataset"
OUTPUT_CSV = "data.csv"
CLASSES = ["stop", "left", "right", "forward", "backward"]

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True,
                       max_num_hands=1,
                       min_detection_confidence=0.5)

HEADER = []
for i in range(21):
    HEADER += ["x%d" % i, "y%d" % i, "z%d" % i]
HEADER.append("label")


def extract_one(image_path):
    """Return the flat 63 keypoint features of one image, or None."""
    image = cv2.imread(image_path)
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = hands.process(image)
    if not result.multi_hand_landmarks:
        return None
    # Take the first detected hand and flatten its 21 3D landmarks to 63 values.
    features = []
    for landmark in result.multi_hand_landmarks[0].landmark:
        features += [landmark.x, landmark.y, landmark.z]
    return features


def main():
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for label in CLASSES:
            folder = os.path.join(DATASET_DIR, label)
            if not os.path.isdir(folder):
                print("skip missing folder:", folder)
                continue
            kept = 0
            for filename in sorted(os.listdir(folder)):
                if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                features = extract_one(os.path.join(folder, filename))
                if features is None:
                    print("no hand found, skipped:", filename)
                    continue
                writer.writerow(features + [label])
                kept += 1
            print("%-9s -> %d samples" % (label, kept))
    print("wrote", OUTPUT_CSV)


if __name__ == "__main__":
    main()
