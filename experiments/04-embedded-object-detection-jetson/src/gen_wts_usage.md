# gen_wts.py Usage and TensorRT Build / Run Commands

Notes for tasks 7 and 8: converting the trained YOLOv5 weights into a TensorRT
engine with [tensorrtx](https://github.com/wang-xinyu/tensorrtx).

---

## 1. Import the model: `gen_wts.py`

Copy `gen_wts.py` from `tensorrtx/yolov5/` into the root directory of the
YOLOv5 project, then run it to dump the PyTorch weights into a plain
little-endian float file (`.wts`).

```bash
cd yolov5
cp ../tensorrtx/yolov5/gen_wts.py .
python3 gen_wts.py -w best.pt
# result: best.wts
```

Notes:

- `-w` is the path of the `.pt` file produced by training (or the downloaded
  pre-trained `yolov5s.pt`).
- `gen_wts.py` writes the file next to the `.pt` file, i.e. `best.pt` becomes
  `best.wts`. The file contains the raw float32 weights plus a small header,
  no pickle and no Python object graph, so the C++ side can read it directly.
- The `.wts` file is only used once, at engine-build time. The class count it
  encodes must agree with `CLASS_NUM` in `yololayer.h` (80 for COCO).

## 2. Set the constants in `yololayer.h` (task 7)

```cpp
static constexpr int MAX_OUTPUT_BBOX_COUNT = 1000;
static constexpr int CLASS_NUM = 80;
static constexpr int INPUT_H = 640;  // must be divisible by 32
static constexpr int INPUT_W = 640;  // must be divisible by 32
```

Then copy the `.wts` file into `tensorrtx/yolov5/`.

## 3. Build tensorrtx/yolov5

```bash
cd tensorrtx/yolov5
sudo su                        # all following work is done as root
mkdir build
cd build
cmake ..
make
```

`cmake ..` locates CUDA and TensorRT inside the JetPack 4.5 image
(`/usr/local/cuda`, `/usr/lib/aarch64-linux-gnu`); `make` produces the
executable `./yolov5`.

## 4. `.wts` -> `.engine` (serialize)

```bash
cd tensorrtx/yolov5/build
cp ../best.wts .
./yolov5 -s best.wts best.engine s
```

| argument | meaning |
| --- | --- |
| `-s` | serialize mode: read the `.wts` and write the engine |
| `best.wts` | input weights |
| `best.engine` | output engine file |
| `s` | model type: `s` = YOLOv5s, `m` / `l` / `x` for the larger variants |

Engine building runs the TensorRT optimizer (layer fusion, kernel
auto-tuning, FP16 selection) and therefore takes several minutes on the
Jetson Nano. The resulting `.engine` is portable only to devices with the
same TensorRT version and GPU architecture.

## 5. Run the engine

Image detection (task 7):

```bash
./yolov5 -d best.engine ../samples
```

`-d` walks a directory of images and writes the annotated results next to the
originals.

Video detection (task 8):

```bash
./yolov5 -v best.engine
```

`-v` opens the camera / local video inside `yolov5_video.cpp`, runs the engine
on every frame, draws the boxes and shows the result in a window (ESC quits).
The annotated stream is also written to `result.mp4`.

## 6. Task 8 rebuild order

1. Back up the `build/` folder of task 7 - it is the acceptance evidence for
   task 7 (`yolov5.cpp` image demo) and must be kept.
2. Replace `yolov5.cpp` with `yolov5_video.cpp` (same name `yolov5.cpp`).
3. Delete `build/` and rebuild:

```bash
cd tensorrtx/yolov5
rm -rf build
mkdir build
cd build
cmake ..
make
```

4. Copy `best.engine` from the backed-up build folder into the new `build/`
   folder - the engine does not have to be regenerated.
5. Run `./yolov5 -v best.engine`.

## 7. Common problems

| symptom | cause / fix |
| --- | --- |
| `cannot open engine file` | the `.engine` was not copied into the current `build/` directory |
| `failed to open the video source` | no USB camera on `/dev/video0`, or the video path is wrong |
| output boxes are shifted | `INPUT_W` / `INPUT_H` in `yololayer.h` differ from the `--imgsz` used when exporting the `.wts` |
| wrong class names | `my_classes[]` order does not match the training data set |
| `cmake` cannot find TensorRT | run inside the JetPack 4.5 image as root, TensorRT 7 ships with it |
