"""Task 7 and Task 8: deploy the trained model on the JetBot and drive.

Task 7 loads the model that was trained on the laptop.  Task 8 converts the
predicted target point into a steering command with four parameters:

    speed_gain      base speed of both motors
    steering_gain   P term: how strongly the car reacts to a lateral offset
    steering_dgain  D term: reacts to how fast the offset changes and damps
                    overshoot of the steering angle
    steering_bias   constant offset between the left and right motor, 0 is fine

    angle       = (pred_x - width / 2) / (width / 2)      # -1 left ... +1 right
    steering    = steering_gain * angle + steering_dgain * (angle - angle_prev) + steering_bias
    left_motor  = speed_gain - steering
    right_motor = speed_gain + steering

Usage:
    python auto_driving.py --model ./model/best_road_following_model.pth
"""

import argparse
import time

import torch
import torchvision

try:
    import ipywidgets.widgets as widgets
except ImportError:  # sliders are only available inside a notebook
    widgets = None


def load_model(model_path):
    """Task 7: rebuild the network and load the trained weights."""
    model = torchvision.models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(512, 2)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model = model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


def set_camera_servo(tilt, pan):
    """Task 8: use the same servo angles as during data collection."""
    try:
        from servoserial import ServoSerial
    except ImportError:
        print('servoserial not available, skipping servo setup')
        return
    servo_device = ServoSerial()
    servo_device.Servo_serial_control(1, tilt)
    servo_device.Servo_serial_control(2, pan)
    time.sleep(0.5)


def make_sliders(args):
    """Create the four sliders used while tuning on the track."""
    if widgets is None:
        return None
    return {
        'speed_gain': widgets.FloatSlider(description='speed gain', min=0.0, max=1.0,
                                          step=0.01, value=args.speed_gain),
        'steering_gain': widgets.FloatSlider(description='steering gain', min=0.0, max=1.0,
                                             step=0.01, value=args.steering_gain),
        'steering_dgain': widgets.FloatSlider(description='steering dgain', min=0.0, max=1.0,
                                              step=0.01, value=args.steering_dgain),
        'steering_bias': widgets.FloatSlider(description='steering bias', min=-0.5, max=0.5,
                                             step=0.01, value=args.steering_bias),
    }


def preprocess(image, size=224):
    """Turn one camera frame (H, W, 3 uint8) into the network input."""
    tensor = torch.as_tensor(image).permute(2, 0, 1).float().div(255.0)
    tensor = torchvision.transforms.functional.resize(tensor, [size, size])
    tensor = torchvision.transforms.functional.normalize(
        tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return tensor.unsqueeze(0)


def parse_args():
    parser = argparse.ArgumentParser(description='Autonomous lane following on the JetBot')
    parser.add_argument('--model', default='./model/best_road_following_model.pth')
    parser.add_argument('--tilt', type=int, default=90, help='tilt servo angle (channel 1)')
    parser.add_argument('--pan', type=int, default=90, help='pan servo angle (channel 2)')
    parser.add_argument('--speed-gain', type=float, default=0.15)
    parser.add_argument('--steering-gain', type=float, default=0.3)
    parser.add_argument('--steering-dgain', type=float, default=0.0)
    parser.add_argument('--steering-bias', type=float, default=0.0)
    parser.add_argument('--image-width', type=int, default=224)
    return parser.parse_args()


def main():
    args = parse_args()
    model = load_model(args.model)
    set_camera_servo(args.tilt, args.pan)
    sliders = make_sliders(args)

    from jetbot import Camera, Robot
    robot = Robot()
    camera = Camera.instance(width=args.image_width, height=args.image_width)

    def gain(name, default):
        return sliders[name].value if sliders is not None else default

    angle_prev = 0.0
    print("run until Ctrl-C; drag the four sliders to tune the car")
    try:
        while True:
            image = camera.value
            if image is None:
                continue

            with torch.no_grad():
                tensor = preprocess(image, args.image_width)
                if torch.cuda.is_available():
                    tensor = tensor.cuda()
                output = model(tensor).cpu().numpy().flatten()
            target_x = float(output[0])

            # ---- steering law: P term + D term + bias -------------------------
            angle = (target_x - args.image_width / 2.0) / (args.image_width / 2.0)
            angle = max(-1.0, min(1.0, angle))
            steering = (gain('steering_gain', args.steering_gain) * angle
                        + gain('steering_dgain', args.steering_dgain) * (angle - angle_prev)
                        + gain('steering_bias', args.steering_bias))
            angle_prev = angle

            speed = gain('speed_gain', args.speed_gain)
            left = max(-1.0, min(1.0, speed - steering))
            right = max(-1.0, min(1.0, speed + steering))
            robot.left_motor.value = left
            robot.right_motor.value = right
            time.sleep(0.01)
    except KeyboardInterrupt:
        print('stopping')
    finally:
        robot.stop()


if __name__ == '__main__':
    main()
