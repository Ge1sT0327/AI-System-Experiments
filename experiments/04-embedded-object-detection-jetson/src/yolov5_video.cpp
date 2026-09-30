/*
 * Task 8 - TensorRT YOLOv5 video inference (tensorrtx/yolov5/yolov5_video.cpp).
 *
 * Self-contained skeleton: preprocess -> infer -> post-process (NMS) -> draw.
 * It is the video counterpart of the image demo of task 7; the two blanks of
 * the task book are marked with "TASK 8 - BLANK 1 / 2" below.
 *
 * Build (see gen_wts_usage.md):
 *   mkdir build && cd build && cmake .. && make
 * Run:
 *   ./yolov5 -v xxx.engine
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <chrono>

#include <opencv2/opencv.hpp>
#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include "yololayer.h"

using namespace nvinfer1;
using namespace Yolo;

// ---------------------------------------------------------------------------
// Global constants and classes
// ---------------------------------------------------------------------------
static const int kInputH = INPUT_H;  // 640
static const int kInputW = INPUT_W;  // 640
static const float kConfThresh = 0.5f;
static const float kNmsThresh = 0.45f;

// TASK 8 - BLANK 1: the class names of the COCO data set (80 classes),
// index 0..79 must match the order used during training.
// modify your classes
char *my_classes[] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
};
static const int kNumClasses = CLASS_NUM;  // 80

// ---------------------------------------------------------------------------
// Small CUDA / logging helpers
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::cerr << "CUDA error " << cudaGetErrorString(err) << std::endl;  \
        }                                                                       \
    } while (0)

class Logger : public ILogger
{
public:
    void log(Severity severity, const char *msg) override
    {
        if (severity != Severity::kINFO)
            std::cout << msg << std::endl;
    }
} gLogger;

// ---------------------------------------------------------------------------
// Letterbox: keep the aspect ratio, pad with gray 114, remember scale/pad
// ---------------------------------------------------------------------------
cv::Mat letterbox(cv::Mat img, float &scale, int &padW, int &padH)
{
    int w = img.cols;
    int h = img.rows;
    scale = std::min(float(kInputW) / w, float(kInputH) / h);
    int newW = int(w * scale);
    int newH = int(h * scale);
    cv::resize(img, img, cv::Size(newW, newH));

    padW = (kInputW - newW) / 2;
    padH = (kInputH - newH) / 2;

    cv::Mat out;
    cv::copyMakeBorder(img, out, padH, kInputH - newH - padH,
                       padW, kInputW - newW - padW,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    return out;
}

// ---------------------------------------------------------------------------
// BGR image -> normalized RGB float buffer of size 3 * INPUT_H * INPUT_W
// ---------------------------------------------------------------------------
void preprocess(cv::Mat &img, float *data)
{
    int area = kInputW * kInputH;
    for (int c = 0; c < 3; ++c)
    {
        for (int i = 0; i < area; ++i)
        {
            int row = i / kInputW;
            int col = i % kInputW;
            // OpenCV loads BGR, YOLOv5 needs RGB, values scaled to [0, 1]
            float v = img.at<cv::Vec3b>(row, col)[2 - c] / 255.0f;
            data[c * area + i] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Infer: one engine, one input binding and three output bindings
// ---------------------------------------------------------------------------
struct Detection
{
    cv::Rect box;
    float conf;
    int classId;
};

class YoloV5Video
{
public:
    YoloV5Video(const std::string &enginePath, int videoW, int videoH) : mW(videoW), mH(videoH)
    {
        loadEngine(enginePath);
        CUDA_CHECK(cudaMalloc(&mBuffers[mInputIndex], mInputSize));
        CUDA_CHECK(cudaMalloc(&mBuffers[mOutputIndex], mOutputSize));
    }

    ~YoloV5Video()
    {
        cudaFree(mBuffers[mInputIndex]);
        cudaFree(mBuffers[mOutputIndex]);
        if (mStream)
            cudaStreamDestroy(mStream);
        if (mContext)
            mContext->destroy();
        if (mEngine)
            mEngine->destroy();
    }

    // Run one frame and return the detected boxes in original image coordinates.
    std::vector<Detection> infer(cv::Mat &frame)
    {
        float scale = 1.0f;
        int padW = 0, padH = 0;
        cv::Mat lb = letterbox(frame.clone(), scale, padW, padH);

        preprocess(lb, mInputCpu);
        CUDA_CHECK(cudaMemcpyAsync(mBuffers[mInputIndex], mInputCpu, mInputSize,
                                   cudaMemcpyHostToDevice, mStream));
        mContext->enqueueV2(mBuffers, mStream, nullptr);
        CUDA_CHECK(cudaMemcpyAsync(mOutputCpu, mBuffers[mOutputIndex], mOutputSize,
                                   cudaMemcpyDeviceToHost, mStream));
        cudaStreamSynchronize(mStream);

        return decode(mOutputCpu, scale, padW, padH);
    }

private:
    void loadEngine(const std::string &enginePath)
    {
        std::ifstream file(enginePath, std::ios::binary);
        if (!file.good())
        {
            std::cerr << "cannot open engine file: " << enginePath << std::endl;
            return;
        }
        file.seekg(0, std::ios::end);
        size_t size = file.tellg();
        file.seekg(0, std::ios::beg);
        std::vector<char> blob(size);
        file.read(blob.data(), size);
        file.close();

        mRuntime = createInferRuntime(gLogger);
        mEngine = mRuntime->deserializeCudaEngine(blob.data(), size, nullptr);
        mContext = mEngine->createExecutionContext();
        CUDA_CHECK(cudaStreamCreate(&mStream));

        mInputIndex = mEngine->getBindingIndex("images");
        mOutputIndex = mEngine->getBindingIndex("output");
        mInputSize = 3 * kInputW * kInputH * sizeof(float);
        mOutputSize = kMaxOutput * sizeof(float);

        mInputCpu = new float[3 * kInputW * kInputH];
        mOutputCpu = new float[kMaxOutput];
    }

    // Output layout of tensorrtx yolov5: num * (bbox[4], conf, classId, classConf)
    std::vector<Detection> decode(float *output, float scale, int padW, int padH)
    {
        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        std::vector<int> ids;

        int num = int(output[0]);  // detection count written by the plugin
        float *det = output + 1;
        for (int i = 0; i < num; ++i)
        {
            float *p = det + i * 7;
            if (p[4] < kConfThresh)
                continue;
            // back to the original frame: undo the padding, then the scale
            int x = int((p[0] - padW) / scale);
            int y = int((p[1] - padH) / scale);
            int w = int(p[2] / scale);
            int h = int(p[3] / scale);
            boxes.push_back(cv::Rect(x, y, w, h));
            scores.push_back(p[4]);
            ids.push_back(int(p[5]));
        }

        std::vector<int> keep;
        cv::dnn::NMSBoxes(boxes, scores, kConfThresh, kNmsThresh, keep);

        std::vector<Detection> result;
        for (int idx : keep)
        {
            Detection d;
            d.box = boxes[idx];
            d.conf = scores[idx];
            d.classId = ids[idx];
            result.push_back(d);
        }
        return result;
    }

    static const int kMaxOutput = 1000 * 7 + 1;

    IRuntime *mRuntime = nullptr;
    ICudaEngine *mEngine = nullptr;
    IExecutionContext *mContext = nullptr;
    cudaStream_t mStream = nullptr;
    void *mBuffers[2] = {nullptr, nullptr};
    int mInputIndex = 0, mOutputIndex = 1;
    size_t mInputSize = 0, mOutputSize = 0;
    float *mInputCpu = nullptr;
    float *mOutputCpu = nullptr;
    int mW = 0, mH = 0;
};

// ---------------------------------------------------------------------------
// Draw boxes and labels on the frame
// ---------------------------------------------------------------------------
void draw(cv::Mat &frame, const std::vector<Detection> &dets)
{
    for (size_t i = 0; i < dets.size(); ++i)
    {
        const Detection &d = dets[i];
        cv::rectangle(frame, d.box, cv::Scalar(0, 255, 0), 2);

        std::string label = std::string(my_classes[d.classId]) + " " +
                            cv::format("%.2f", d.conf);
        int base = 0;
        cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &base);
        cv::rectangle(frame, cv::Point(d.box.x, d.box.y - ts.height - 4),
                      cv::Point(d.box.x + ts.width, d.box.y), cv::Scalar(0, 255, 0), -1);
        cv::putText(frame, label, cv::Point(d.box.x, d.box.y - 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
    }
}

// ---------------------------------------------------------------------------
int main(int argc, char **argv)
{
    std::string enginePath;
    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        if (arg == "-v" && i + 1 < argc)
            enginePath = argv[++i];
    }
    if (enginePath.empty())
    {
        std::cout << "usage: ./yolov5 -v xxx.engine" << std::endl;
        return -1;
    }

    // TASK 8 - BLANK 2: open the video source.
    //   read local videos
    //   cv::VideoCapture capture("/home/nano/Videos/video.mp4");
    //   use camera.
    cv::VideoCapture capture(0);
    if (!capture.isOpened())
    {
        std::cerr << "failed to open the video source" << std::endl;
        return -1;
    }

    int fps = int(capture.get(cv::CAP_PROP_FPS));
    if (fps <= 0)
        fps = 30;
    int w = int(capture.get(cv::CAP_PROP_FRAME_WIDTH));
    int h = int(capture.get(cv::CAP_PROP_FRAME_HEIGHT));

    cv::VideoWriter writer("result.mp4", cv::VideoWriter_fourcc(*'mp4v'), fps, cv::Size(w, h));

    YoloV5Video yolo(enginePath, w, h);

    cv::Mat frame;
    while (capture.read(frame))
    {
        std::vector<Detection> dets = yolo.infer(frame);
        draw(frame, dets);

        writer.write(frame);
        cv::imshow("yolov5-tensorrt", frame);

        if (cv::waitKey(1) == 27)  // ESC to quit
            break;
    }

    capture.release();
    writer.release();
    cv::destroyAllWindows();
    std::cout << "finished, results are saved to result.mp4" << std::endl;
    return 0;
}
