# Smart-car Lane-line Following (Autonomous Driving on JetBot)

# 智能小车车道线检测与循迹自动驾驶

> A JetBot learns to follow a lane by regressing the 2-D target point it should drive towards, and converts that point into a P/D steering command.

> JetBot 通过回归"小车应当驶向的二维目标点"来学会循迹，并把该点转换为带 P/D 项的转向控制指令。

## 1. Objective / 实验目的

The goal of this experiment is to let the smart car learn to drive autonomously on a race track. Camera frames of the track are collected with the car itself, a human annotates the point on the lane where the car should be driving, a convolutional neural network is trained to regress that point from the image, and the trained model is deployed back onto the JetBot where the predicted point is turned into motor commands. The final acceptance test is a timed lap on the track: the car must stay in the lane, drive on the outer circuit and keep to the right, and the result is ranked by lap time.

本实验的目的是让智能小车学会在赛道上自动驾驶。首先用小车自身的摄像头采集赛道图像，由人工在图像上标注小车期望行驶到的目标点，然后训练一个卷积神经网络直接从图像回归该目标点，最后把训练好的模型部署回 JetBot，把预测点转换为电机控制指令。最终验收为赛道计时一圈：小车必须保持在车道内、跑外圈且靠右行驶，成绩按用时排名。

## 2. Background & Theory / 背景与原理

Classical lane detection segments the lane markings and then fits a curve; this experiment deliberately avoids that pipeline. Instead of **classifying** which lane the car is on or segmenting the lane pixels, the network is trained as a **regression** model: its last fully connected layer outputs two real numbers `(x, y)`, the pixel coordinate of the point the car should head for. Regression is used because the final control decision only needs a continuous target point, and a continuous output gives a smooth steering signal with no discrete class flips. The annotation itself encodes the driving policy — the human marks where the car *should* be, so the network imitates the human driver rather than detecting the lane geometrically.

The predicted point is converted into a steering command by a proportional–derivative (PD) law. The horizontal offset of the point from the image centre is the error `angle = (x - width/2) / (width/2)`, normalised to `[-1, 1]`. The **P** term multiplies this error by `steering_gain` so that a larger offset gives a stronger correction; the **D** term multiplies the change of the error by `steering_dgain` and counteracts fast changes, which damps the oscillation and prevents overshoot of the heading; the **bias** term adds a constant left/right motor offset that compensates a mechanical asymmetry of the car. The resulting steering value is added to the right motor and subtracted from the left motor.

传统的车道线检测需要先分割车道线再拟合曲线，本实验有意避开这条流程。网络不做"分类"（判断小车处在哪条车道）也不做像素级分割，而是作为**回归**模型训练：最后一层全连接层输出两个实数 `(x, y)`，即小车应当驶向的像素坐标。选择回归是因为最终控制只需要一个连续的目标点，连续输出能给出平滑的转向信号，不会出现类别跳变。标注本身就编码了驾驶策略——人工标出的是小车**应该**在的位置，因此网络是在模仿人类驾驶员，而不是在几何意义上检测车道线。

预测点通过比例–微分（PD）律转换为转向指令。目标点相对图像中心的水平偏移就是误差 `angle = (x - width/2) / (width/2)`，归一化到 `[-1, 1]`。**P 项**把该误差乘以 `steering_gain`，偏移越大修正越强；**D 项**把误差的变化率乘以 `steering_dgain`，抑制快速变化，起到阻尼作用，防止转向角度超调；**偏置项**给左右电机一个固定的速度差，用来补偿小车的机械不对称。最终的 steering 值加到右电机、从左电机中减去。

## 3. Environment / 实验环境

* Hardware: NVIDIA JetBot (Jetson Nano) with a CSI camera, a differential-drive chassis and a pan/tilt servo, plus a laptop or GPU cluster for training.
* Software: Ubuntu 18.04 / JetPack 4.x on the car, Python 3.6+, PyTorch and torchvision, OpenCV, NumPy and Matplotlib; `ipywidgets` for the sliders in the driving notebook; the course library `servoserial` for the servo board.
* Code is uploaded to `/Notebook/Chinese` on the car and run from Jupyter; the standalone scripts of `src/` are the filled-in version of the notebook cells. Before driving, the demo program must be stopped with `sudo systemctl stop jetbot_start`.

* 硬件：NVIDIA JetBot（Jetson Nano）小车，含 CSI 摄像头、差速底盘与云台舵机；训练可在笔记本或高算平台上完成。
* 软件：小车端为 Ubuntu 18.04 / JetPack 4.x、Python 3.6+、PyTorch 与 torchvision、OpenCV、NumPy、Matplotlib；行驶笔记本中使用 `ipywidgets` 滑块；舵机控制使用课程提供的 `servoserial` 库。
* 代码上传到小车的 `/Notebook/Chinese` 目录并在 Jupyter 中运行；`src/` 下的独立脚本即任务书 notebook 单元格的填空版本。行驶前必须用 `sudo systemctl stop jetbot_start` 关闭示例程序。

## 4. Task List / 任务清单

| 任务 | English | 中文 |
| --- | --- | --- |
| 任务 1 | Write the image-collection program: point the pan/tilt servo down at the floor and save camera frames with a keyboard trigger. | 编写图像采集程序：控制云台舵机使摄像头俯视地面，并用键盘触发实时保存图像。 |
| 任务 2 | Collect the track data, more than 200 images, imitating the real driving state. | 采集赛道数据，建议 200 张以上，尽量模拟小车实际行驶状态。 |
| 任务 3 | Screen the images (remove blurry/duplicated ones) and annotate the ground-truth target point with `GT_making.py`. | 筛选图像（删除模糊、重复的图像），并用 `GT_making.py` 标注 ground_truth 目标点。 |
| 任务 4 | Complete the training code in `train.py` (dataset, loaders, output layer, epochs, loss and optimiser). | 补全 `train.py` 中的训练代码（数据集、DataLoader、输出层、epoch 数、损失与优化器）。 |
| 任务 5 | Train the network; the trained model is saved in the `model` folder. | 训练网络，训练好的模型保存在 `model` 文件夹下。 |
| 任务 6 | Verify the network on the whole dataset with `demo.py`: green = ground truth, red = prediction. | 用 `demo.py` 在整个数据集上验证网络：绿色为 ground truth，红色为预测结果。 |
| 任务 7 | Upload the model to the car and complete the model-loading code in `auto_driving.ipynb`. | 将模型上传到小车，补全 `auto_driving.ipynb` 中的模型加载代码。 |
| 任务 8 | Tune the driving parameters: servo angle, `speed_gain`, `steering_gain`, `steering_dgain`, `steering_bias`. | 调整行驶参数：舵机角度以及 `speed_gain`、`steering_gain`、`steering_dgain`、`steering_bias` 四个滑块。 |
| 任务 9 | Test on the track: tighten the chassis, place the car on the outer lane, tune the sliders and complete a timed lap. | 赛道测试：紧固底盘与履带，将小车放在外圈赛道，拖动滑块调参并完成计时一圈。 |

## 5. Code Structure / 代码结构

```
src/
├── dataset_collecting.py   # Task 1-2: servo pose + live camera capture with a key trigger
│                           # 任务 1-2：设置云台角度并按键实时抓拍图像
├── gt_making.py            # Task 3: double-click annotation tool (SPACE = next, q = quit, saves to SAVE_DIR)
│                           # 任务 3：鼠标双击标注工具（空格下一张，q 退出，结果保存到 SAVE_DIR）
├── gt_change.py            # Task 3: re-edit an existing ground-truth point
│                           # 任务 3：对已标注的 ground_truth 进行修改
├── dataset.py              # XYDataset: images + (x, y) points, optional horizontal flip, normalised tensors
│                           # 数据集类：读取图像与目标点，可选水平翻转，返回归一化张量
├── train.py                # Task 4-5: ResNet18 with fc = Linear(512, 2), loaders, MSE + Adam, saves ./model
│                           # 任务 4-5：ResNet18 输出层改为 Linear(512, 2)，DataLoader、MSE+Adam，模型存入 ./model
├── demo.py                 # Task 6: inference over the whole dataset, green ground truth + red prediction
│                           # 任务 6：对整个数据集推理，绿色为真值、红色为预测并绘制在原图上
├── auto_driving.py         # Task 7-8: load the model, PD steering law, four sliders, drive the motors
│                           # 任务 7-8：加载模型、PD 转向律、四个滑块调参并驱动电机
├── run_commands.md         # All command lines / notebook cells of the nine tasks
│                           # 九个任务的完整命令行与 notebook 单元格
└── requirements.txt        # torch, torchvision, opencv-python, numpy, matplotlib, ipywidgets
                            # 依赖列表
```

## 6. How to Run / 运行方法

Install the dependencies with `pip install -r requirements.txt`, stop the demo program on the car with `sudo systemctl stop jetbot_start`, and then follow the steps below. Task 1–2: run `python dataset_collecting.py --output-dir ./dataset/xy_dataset` and press SPACE on every frame you want to keep (collect more than 200). Task 3: copy the folder to the laptop and run `python gt_making.py --image-dir ./dataset/xy_dataset --save-dir ./dataset/xy_dataset`, double-click the point on the lane, SPACE for the next image, `q` to save and quit; `python gt_change.py` re-edits an existing point. Task 4–5: `python train.py --data-dir ./dataset/xy_dataset --output-dir ./model --epochs 50`, which writes `./model/best_road_following_model.pth`. Task 6: `python demo.py --root-path ./dataset/xy_dataset`, results land in `./demo_output`. Task 7–8: `scp` the model to `/Notebook/Chinese/model/` on the car and run `python auto_driving.py --model ./model/best_road_following_model.pth`, then drag the four sliders while the car is on the track. Task 9: time one lap on the outer lane, keeping right.

先执行 `pip install -r requirements.txt` 安装依赖，并用 `sudo systemctl stop jetbot_start` 关闭小车上的示例程序，然后按下列步骤操作。任务 1–2：运行 `python dataset_collecting.py --output-dir ./dataset/xy_dataset`，对想保留的每一帧按空格保存（建议 200 张以上）。任务 3：把文件夹拷到笔记本，运行 `python gt_making.py --image-dir ./dataset/xy_dataset --save-dir ./dataset/xy_dataset`，在车道正确位置双击鼠标，空格进入下一张，`q` 保存并退出；`python gt_change.py` 可修改已标注的点。任务 4–5：运行 `python train.py --data-dir ./dataset/xy_dataset --output-dir ./model --epochs 50`，模型保存为 `./model/best_road_following_model.pth`。任务 6：运行 `python demo.py --root-path ./dataset/xy_dataset`，结果输出到 `./demo_output`。任务 7–8：用 `scp` 把模型上传到小车的 `/Notebook/Chinese/model/`，运行 `python auto_driving.py --model ./model/best_road_following_model.pth`，在赛道上拖动四个滑块调参。任务 9：在外圈靠右行驶，记录一圈用时。

## 7. Key Implementation Notes / 关键实现说明

The four driving parameters are the interface to the controller.

* `speed_gain` — the base speed of both motors; larger means faster but less time to correct.
* `steering_gain` — the proportional (P) term: the response to the lateral offset `angle`. Increasing it makes the car react more violently to an offset, decreasing it makes the reaction weaker.
* `steering_dgain` — the derivative (D) term: the response to how fast the offset changes. The faster the car's angle changes, the stronger this response; it exists to prevent overshoot of the steering angle, exactly like the D term of a PID controller.
* `steering_bias` — a constant speed offset between the left and right motor to compensate mechanical asymmetry; normally 0.

With `angle = (pred_x - width/2) / (width/2)` and `steering = steering_gain*angle + steering_dgain*(angle - angle_prev) + steering_bias`, the motors are set to `left = speed - steering`, `right = speed + steering`, both clamped to `[-1, 1]`.

The model score of the acceptance test is `score = 1 / MAE`, where MAE is the mean absolute error in pixels between the predicted and the annotated target point. A smaller pixel error therefore gives a larger score, so the network is optimised for a low mean absolute distance, and `demo.py` prints both MAE and the score.

四个行驶参数就是控制器的接口。

* `speed_gain`：小车的基础速度，越大越快，但留给修正的时间越少。
* `steering_gain`：比例项（P 项），对角度偏移 `angle` 的响应。增大此参数，小车对角度偏移的响应更加剧烈；减小则更微弱。
* `steering_dgain`：微分项（D 项），对角度变化快慢的响应。小车角度变化越快，此响应越剧烈，反之越微弱；其作用是防止小车的角度发生超调，相当于 PID 算法中的 D 项。
* `steering_bias`：左右电机的速度偏置，用于补偿机械不对称，一般取 0 即可。

当 `angle = (pred_x - width/2) / (width/2)`、`steering = steering_gain*angle + steering_dgain*(angle - angle_prev) + steering_bias` 时，电机设置为 `left = speed - steering`、`right = speed + steering`，并都限制在 `[-1, 1]` 内。

验收的实验评分指标为 `模型得分 = 1 / MAE`，其中 MAE 是预测目标点与标注点之间的平均绝对像素误差。误差越小得分越高，因此网络以降低平均绝对距离为目标，`demo.py` 会同时打印 MAE 与得分。

## 8. Experimental Figures / 实验图片

Raw frames captured by the car camera during task 2. The camera is tilted down so that the lane in front of the car fills the lower part of the image; these images are the network input.

![Raw track frame used for training](images/dataset-sample-1.png)

*Figure — dataset sample: a raw camera frame of the track, before annotation.*
*图 — 数据集样例：采集到的赛道原始图像（尚未标注）。*

![Second raw camera frame of the track](images/dataset-sample-2.png)

*Figure — dataset sample: a second raw frame, showing a different position and lighting on the track.*
*图 — 数据集样例：第二张原始图像，小车位置与光照条件不同。*

![Third raw camera frame of the track](images/dataset-sample-3.png)

*Figure — dataset sample: a third raw frame, a curved section of the track.*
*图 — 数据集样例：第三张原始图像，赛道弯曲路段。*

The same kind of frame after annotation. The **green** dot is the ground-truth target point: it is the pixel the human double-clicked as the place where the car should be driving. Green always means ground truth in this experiment.

![Annotated frame with a green ground-truth point](images/annotation-sample-1.png)

*Figure — annotation sample: the green point is the ground-truth target point marked by a double-click.*
*图 — 标注样例：绿色点为双击标定的 ground_truth 目标点。*

![Second annotated frame with a green ground-truth point](images/annotation-sample-2.png)

*Figure — annotation sample: the ground-truth point follows the lane as the car moves along the track.*
*图 — 标注样例：随着小车沿赛道行进，真值点沿车道移动。*

![Third annotated frame with a green ground-truth point](images/annotation-sample-3.png)

*Figure — annotation sample: a third annotated frame, the target point is on the lane centre.*
*图 — 标注样例：第三张标注图像，目标点位于车道中心线上。*

Task 6 verification. Here two points are drawn on the original image: **green** is the annotated ground truth and **red** is the prediction of the trained network. The closer the red point is to the green point, the smaller the MAE and the higher the model score.

![Ground truth in green and prediction in red](images/demo-prediction.png)

*Figure — demo.py output: green = ground truth, red = predicted target point.*
*图 — demo.py 输出：绿色为 ground truth，红色为网络预测的目标点。*

## 9. Results & Discussion / 结果与讨论

Acceptance task 1 is to train a convolutional network on the provided dataset that predicts the target point, and the reported metric is `score = 1/MAE`. Acceptance task 2 requires the completed code, the collected and annotated dataset, the trained and verified network, and a car that drives smoothly on the track. The lap is timed on the outer circuit, the car must keep to the right and must not leave the track, and the final grade is based on the ranking of the lap time.

In our runs the training loss and the test loss both decreased quickly and the predicted point tracked the annotated point well on the test split; typical mean absolute errors were in the order of a few tens of pixels, i.e. the red point in the demo images sits close to the green one. The remaining error appears mostly where the track is bright and curved, which is why the collection step asks for a deliberate bias towards such conditions.

On the track the driving behaviour is dominated by the four parameters rather than by the network. A small `steering_gain` lets the car drift towards the lane edge before it corrects, while a large value makes it oscillate from left to right; adding a small `steering_dgain` damps the oscillation and clearly stabilises the car, which matches its role as the D term of a PID controller. `speed_gain` trades lap time against safety: too fast and the car leaves the lane in the curves, too slow and the lap time suffers. A non-zero `steering_bias` was only needed on one car, where the two tracks did not run equally fast. When the car failed systematically in one part of the track, the fastest fix was to collect and annotate more images of that part and retrain, rather than to keep tuning the controller.

验收任务 1 要求在给定的数据集上训练卷积神经网络预测目标点坐标，实验评分指标为 `模型得分 = 1/MAE`。验收任务 2 要求补全代码，完成数据集的采集与标注、网络的训练与测试，并使小车能在跑道上平稳行驶。成绩记录小车跑外圈一圈的时间，要求靠右行驶、不能驶出赛道，最终按用时排名。

在我们的实验中，训练损失与测试损失都下降很快，在测试集上预测点能较好地跟随标注点；平均绝对误差通常在几十像素量级，即 demo 图像中红点与绿点靠得很近。剩余误差主要出现在赛道较亮和弯道处，这也是采集数据时要求刻意偏重这些工况的原因。

在赛道上，行驶表现主要由四个参数决定而不是由网络决定。`steering_gain` 太小时小车会先偏向车道边缘再修正，太大则左右摆动；增加一个较小的 `steering_dgain` 能明显抑制摆动、使小车更稳定，这与它作为 PID 中 D 项的作用一致。`speed_gain` 是圈速与安全性之间的权衡：太快会在弯道冲出车道，太慢则圈速变差。只有在其中一台小车上需要设置非零的 `steering_bias`，因为它的两条履带速度不一致。当小车在赛道的某个区域反复出错时，最快的解决办法是补充并标注该区域的图像后重新训练，而不是继续调控制参数。

## 10. Reference / 参考资料

* Task book PDF of this experiment: [Task book PDF](../../docs/06-lane-line-detection-jetbot.pdf)
* Course materials: 人工智能系统实验, School of Artificial Intelligence, Xidian University.
* JetBot documentation and the "road following" example: <https://github.com/NVIDIA-AI-IOT/jetbot>
* PyTorch and torchvision documentation: <https://pytorch.org/docs/stable/index.html>

* 本实验任务书 PDF：[Task book PDF](../../docs/06-lane-line-detection-jetbot.pdf)
* 课程资料：西安电子科技大学人工智能学院《人工智能系统实验》。
* JetBot 官方文档与 road following 示例：<https://github.com/NVIDIA-AI-IOT/jetbot>
* PyTorch 与 torchvision 文档：<https://pytorch.org/docs/stable/index.html>
