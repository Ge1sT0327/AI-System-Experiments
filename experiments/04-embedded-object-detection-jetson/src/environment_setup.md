# Jetson Nano Environment Setup (Tasks 3 & 4)

Target platform: NVIDIA Jetson Nano 4GB, JetPack 4.5 (L4T 32.5), Ubuntu 18.04,
Python 3.6, CUDA 10.2, cuDNN 8.0, TensorRT 7.1.

The JetPack 4.5 image already ships CUDA, cuDNN, TensorRT, OpenCV, `python3-pip`
and most of the YOLOv5 dependencies. Only PyTorch, torchvision and scipy still
have to be installed by hand.

Enter the root user first (password `nano0000`); all installation and all later
experiments are done as root.

```bash
sudo su
```

## Task 3 - PyTorch and torchvision

### 3.1 Python package manager

```bash
sudo apt-get install python3-pip
```

### 3.2 Dependencies and numpy / Cython

```bash
apt-get install libopenblas-base libopenmpi-dev
pip3 install Cython numpy
```

`libopenblas-base` provides the BLAS backend PyTorch links against, and
`libopenmpi-dev` provides the MPI headers needed by the distributed module.
`numpy` and `Cython` must be present before the wheel is installed.

### 3.3 PyTorch 1.7.0 wheel (aarch64)

NVIDIA publishes pre-built wheels for the Jetson; there is no aarch64 wheel on
PyPI, so the local file has to be used:

```bash
pip3 install torch-1.7.0-cp36-cp36m-linux_aarch64.whl
```

The `cp36` tag means CPython 3.6, `linux_aarch64` means the 64-bit ARM build.

### 3.4 torchvision 0.8.1 from source

torchvision 0.8.1 matches PyTorch 1.7.0 and has to be compiled because its
release predates the aarch64 wheels.

```bash
apt-get install libjpeg-dev zlib1g-dev
git clone --branch v0.8.1 https://github.com/pytorch/vision.git vision-0.8.1
cd vision-0.8.1
python3 setup.py install
```

`libjpeg-dev` and `zlib1g-dev` are required by the image decode/encode
extensions that torchvision builds during `setup.py install`.

### 3.5 Verify

```bash
python3 -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
python3 -c "import torch; print(torch.cuda.is_available())"
```

Expected output: `1.7.0 0.8.1` and `True` (see figure 5 in the README).

## Task 4 - remaining libraries

Everything listed in `requirements.txt` (matplotlib, tensorboard, PyYAML,
tqdm, seaborn, pandas, ...) is already baked into the image; install a missing
package either from pip or from source:

```bash
pip3 install <package>
# or
cd <package-src>
python3 setup.py install
```

Only scipy is still missing and has to be installed:

```bash
pip3 install scipy
```

Optional cleanup / sanity check of the full set:

```bash
pip3 install -r requirements.txt
python3 -c "import scipy, matplotlib; print(scipy.__version__, matplotlib.__version__)"
```

## Extra: OpenCV check (used by both detect.py and the C++ demo)

```bash
python3 -c "import cv2; print(cv2.__version__)"
```

JetPack 4.5 provides OpenCV 4.1.1 with the GStreamer and V4L2 backends already
enabled, which is what makes `--source 0` (USB camera) work in task 6.

## Summary of the commands actually needed on the prepared image

```bash
sudo su
pip3 install Cython numpy
pip3 install torch-1.7.0-cp36-cp36m-linux_aarch64.whl
cd vision-0.8.1 && python3 setup.py install && cd ..
pip3 install scipy
```
