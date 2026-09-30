# Task 6 - install the libraries needed by recognition.ipynb on JetBot

All passwords on the car are `yahboom` (user and root). The USB drive with the
downloaded `.whl` files is inserted into the USB port on the side of the car and
**must stay plugged in for the whole experiment**.

## 1. Find the device name of the USB drive

```bash
ls /dev/sd*
# or, to see where the system put the drive:
dmesg | tail
```

The output shows the space the system assigned to the USB drive (for example
`/dev/sda1`); note that name down, it is needed in step 3.

## 2. Create a mount point

```bash
sudo mkdir /mnt/usb
ls /
```

`ls` now lists `usb`, which means the mount point was created successfully.

## 3. Mount the USB drive

```bash
sudo mount /dev/sda1 /mnt/usb
ls /mnt/usb
```

If the `whl` files are listed, the mount worked.

## 4. Upgrade pip

```bash
python3 -m pip install --upgrade pip
pip
```

After the upgrade, `pip` must list a `debug` sub-command, otherwise the version
is still too old for the wheels shipped with this experiment.

## 5. Install the third-party libraries one by one

```bash
pip install /mnt/usb/numpy-*.whl
pip install /mnt/usb/opencv_python-*.whl
pip install /mnt/usb/opencv_contrib_python-*.whl
pip install /mnt/usb/mediapipe-*.whl
```

Install in this order: numpy first, then opencv, then opencv-contrib, then
mediapipe (mediapipe depends on the two OpenCV packages).

## 6. IMPORTANT - uninstall opencv-python

```bash
pip uninstall opencv-python
```

mediapipe and the JetBot camera package cannot share the same OpenCV build: with
`opencv-python` still installed the car camera fails to initialize, so this step
is mandatory. After uninstalling, `opencv-contrib-python` remains and provides
`cv2` for the recognition notebook.

## 7. Unmount the USB drive (only after everything is installed)

```bash
sudo umount /mnt/usb
```
