# Run commands

Filled-in version of the notebook cells and code skeletons of the task book.
Run the commands from the `src/` folder unless stated otherwise.

## 0. Preparation

```bash
# stop the demo program that runs at boot, otherwise it fights for the motors
sudo systemctl stop jetbot_start

# ssh access to the car; the course code lives in /Notebook/Chinese
ssh jetbot@<car-ip>
cd /Notebook/Chinese
```

```bash
# on the laptop or on the high-performance cluster
pip install -r requirements.txt
```

## Task 1 & 2 - collect the dataset

Notebook cell (`datasetCollecting.ipynb`):

```python
from servoserial import ServoSerial
import time

servo_device = ServoSerial()
# channel 1 = tilt, channel 2 = pan; 90 degrees points the camera at the floor
servo_device.Servo_serial_double_control(1, 90, 2, 90)
```

Standalone script version (same behaviour, keyboard trigger):

```bash
python dataset_collecting.py --output-dir ./dataset/xy_dataset --tilt 90 --pan 90
# SPACE or s = save one frame, q = quit; collect more than 200 images
```

## Task 3 - annotate the ground truth

Download the image folder to the laptop and run:

```bash
python gt_making.py --image-dir ./dataset/xy_dataset --save-dir ./dataset/xy_dataset
# double-click the wanted point, SPACE = next image, q = quit and save

python gt_change.py --image-dir ./dataset/xy_dataset --save-dir ./dataset/xy_dataset
# double-click to move an existing ground-truth point
```

## Task 4 & 5 - train the network

```bash
python train.py --data-dir ./dataset/xy_dataset --output-dir ./model --epochs 50
# the trained weights are saved as ./model/best_road_following_model.pth
```

Filled-in skeleton values used above:

```python
dataset = XYDataset('./dataset/xy_dataset', random_hflips=False)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)
model.fc = torch.nn.Linear(512, 2)   # the output is a 2-D coordinate point
NUM_EPOCHS = 50
```

## Task 6 - verify on the dataset

```bash
python demo.py --root-path ./dataset/xy_dataset --model ./model/best_road_following_model.pth
# green = ground truth, red = prediction; result in ./demo_output
```

## Task 7 & 8 - deploy on the car and tune the parameters

```bash
# 1. copy the model to the car
scp ./model/best_road_following_model.pth jetbot@<car-ip>:/Notebook/Chinese/model/

# 2. run the driving script (or the auto_driving.ipynb cells)
python auto_driving.py --model ./model/best_road_following_model.pth \
    --speed-gain 0.15 --steering-gain 0.3 --steering-dgain 0.0 --steering-bias 0.0
```

Notebook cell of task 7 (`auto_driving.ipynb`):

```python
import torch
import torchvision

model = torchvision.models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(512, 2)
model.load_state_dict(torch.load('model/best_road_following_model.pth'))
model = model.eval().cuda()
```

Notebook cells of task 8 (servo angle and the four sliders):

```python
servo_device.Servo_serial_control(1, 90)   # tilt
servo_device.Servo_serial_control(2, 90)   # pan
```

```python
import ipywidgets.widgets as widgets
from IPython.display import display

speed_gain_slider = widgets.FloatSlider(description='speed gain', min=0.0, max=1.0, step=0.01, value=0.15)
steering_gain_slider = widgets.FloatSlider(description='steering gain', min=0.0, max=1.0, step=0.01, value=0.30)
steering_dgain_slider = widgets.FloatSlider(description='steering dgain', min=0.0, max=1.0, step=0.01, value=0.0)
steering_bias_slider = widgets.FloatSlider(description='steering bias', min=-0.5, max=0.5, step=0.01, value=0.0)
display(speed_gain_slider, steering_gain_slider, steering_dgain_slider, steering_bias_slider)
```

```python
# angle = lateral offset of the predicted point, -1 = left, +1 = right
angle = (target_x - width / 2) / (width / 2)
steering = (steering_gain_slider.value * angle
            + steering_dgain_slider.value * (angle - angle_prev)
            + steering_bias_slider.value)
angle_prev = angle

left_speed = speed_gain_slider.value - steering
right_speed = speed_gain_slider.value + steering
robot.left_motor.value = max(min(left_speed, 1.0), -1.0)
robot.right_motor.value = max(min(right_speed, 1.0), -1.0)
```

## Task 9 - test on the track

```bash
# tighten the tracks and the frame with a screwdriver first
sudo systemctl stop jetbot_start   # make sure the demo program is off
```

Place the car on the outer lane, keep right, start the driving cell and drag
the four sliders until the car stays in the lane. One lap is timed for the
final ranking.
