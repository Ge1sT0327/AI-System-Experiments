#ifndef TRT_YOLOLAYER_H
#define TRT_YOLOLAYER_H

/*
 * Task 7 - completed constants of tensorrtx/yolov5/yololayer.h.
 *
 * Original skeleton (lines 20-22 of the task book):
 *
 *     static constexpr int MAX_OUTPUT_BBOX_COUNT = 1000;
 *     static constexpr int CLASS_NUM = ???;
 *     static constexpr int INPUT_H = ???;  // yolov5's input height and
 *     width must be divisible by 32.
 *     static constexpr int INPUT_W = ???;
 *
 * Filled in:
 *     CLASS_NUM = 80  -> the COCO data set used by the pre-trained YOLOv5
 *                        model (person, bicycle, car, ... , toothbrush).
 *     INPUT_H   = 640 -> the inference resolution used in tasks 5, 6 and 7
 *                        (--imgsz 640).
 *     INPUT_W   = 640
 *
 * 640 is divisible by 32 (640 / 32 = 20), which is mandatory here: the three
 * detection heads of YOLOv5 run after a total stride of 8, 16 and 32, so a
 * size that is not a multiple of 32 produces a fractional grid and the
 * output tensor shapes no longer match the shapes baked into the .wts file.
 */

namespace Yolo
{
    static constexpr int CHECK_COUNT = 3;
    static constexpr float IGNORE_THRESH = 0.1f;
    static constexpr int MAX_OUTPUT_BBOX_COUNT = 1000;
    static constexpr int CLASS_NUM = 80;
    static constexpr int INPUT_H = 640;  // yolov5's input height and width must be divisible by 32.
    static constexpr int INPUT_W = 640;

    static constexpr int LOCATIONS = 4;
    struct alignas(float) Detection
    {
        // x y w h
        float bbox[LOCATIONS];
        float det_confidence;
        float class_id;
        float class_confidence;
    };
}

#endif // TRT_YOLOLAYER_H
