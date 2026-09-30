# Task 7 - the logic of "recognition.ipynb" deployed on JetBot.
# Loads model.pt, reads 21 MediaPipe keypoints from the car camera and drives
# the motors, the RGB LED and the buzzer according to the recognized gesture.
# Split this file into notebook cells at the markers.
import time

import cv2
import ipywidgets.widgets as widgets
import mediapipe as mp
import numpy as np
import torch
from IPython.display import display
from jetbot import Camera, Robot, bgr8_to_jpeg

from model import GestureNet
# RGB_Lib.py is uploaded together with model.pt (task 7).
from RGB_Lib import RGB_Module

# ---------------------------------------------------------------- cell 1 ----
# Initialize the camera and show the live picture.
camera = Camera.instance(width=224, height=224)
image = widgets.Image(format="jpeg", width=300, height=300)
camera_link = widgets.jslink((camera, "value"), (image, "value"))
display(image)

# ---------------------------------------------------------------- cell 2 ----
# Deploy the trained network.
CLASSES = ["stop", "left", "right", "forward", "backward"]
DEVICE = torch.device("cpu")   # Jetson Nano runs inference on the CPU here
LEFT_SPEED, RIGHT_SPEED = 0.25, 0.25

net = GestureNet(len(CLASSES)).to(DEVICE)
net.load_state_dict(torch.load("model.pt", map_location=DEVICE))
net.eval()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Reduce the load on the car: stop streaming the camera to the browser.
# The camera itself keeps working on JetBot.
camera.unobserve_all()
time.sleep(1.0)

# ---------------------------------------------------------------- cell 3 ----
# Robot instance that drives motors, RGB LED and buzzer.
robot = Robot()
rgb = RGB_Module()


def set_led(color):
    """Per-gesture light effect, color is (r, g, b) with 0-255 values."""
    rgb.set_color(color[0], color[1], color[2])


def stop():
    robot.stop()
    set_led((255, 0, 0))          # red


def left():
    robot.left(speed=LEFT_SPEED)
    set_led((0, 0, 255))          # blue


def right():
    robot.right(speed=RIGHT_SPEED)
    set_led((0, 255, 0))          # green


def forward():
    robot.forward(speed=LEFT_SPEED)
    set_led((255, 255, 255))      # white


def backward():
    robot.backward(speed=LEFT_SPEED)
    set_led((255, 255, 0))        # yellow


ACTIONS = {"stop": stop, "left": left, "right": right,
           "forward": forward, "backward": backward}


def predict(frame):
    """Return the gesture name of a BGR frame, or None when no hand is found."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)
    if not result.multi_hand_landmarks:
        return None
    features = []
    for landmark in result.multi_hand_landmarks[0].landmark:
        features += [landmark.x, landmark.y, landmark.z]
    tensor = torch.from_numpy(np.array(features, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        return CLASSES[int(net(tensor).argmax(1).item())]


# ---------------------------------------------------------------- cell 4 ----
# Timed capture loop: grab a frame every PERIOD seconds and act on it.
PERIOD = 1.0
RUNNING = False


def run(period=PERIOD):
    global RUNNING
    RUNNING = True
    while RUNNING:
        gesture = predict(camera.value)
        if gesture is not None:
            print(gesture)
            ACTIONS[gesture]()
        else:
            robot.stop()
            set_led((0, 0, 0))
        time.sleep(period)


# In the notebook, call run() in one cell and stop the car with:
#   RUNNING = False
#   robot.stop()
#   set_led((0, 0, 0))
