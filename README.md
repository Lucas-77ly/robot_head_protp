# robot_head_proto

机器人头部原型工程，用于验证“视觉检测 + 云台控制 + 语音交互 + 大模型对话”的完整链路。

当前主线能力是：Orbbec RGB 相机采集画面，S100 BPU 运行人脸检测模型，GUI 显示画面和检测框，并通过串口控制双电机云台完成人脸跟踪。语音识别、Dify 对话和 TTS 播报作为可选能力接入。

## 功能状态

- BPU 人脸检测：已跑通，默认模型为 `bpu/yolov8-face_nashe_640x640_nv12.hbm`。
- GUI 人脸跟踪：已跑通，支持 Orbbec 相机、检测框显示、云台连接、归中、点头、摇头和跟踪控制。
- 电机控制：通过串口连接双 MG4010E 电机，默认串口为 `/dev/ttyUSB0`。
- 语音控制：支持本地 ASR 文本识别，并可通过 `config/voice_command_map.json` 映射控制意图。
- 大模型对话：支持 Dify HTTP 接口，需自行配置 API 地址和 Key。
- 语音播报：支持 `edge-tts`、`espeak`、`spd-say` 等后端，推荐优先使用 `edge-tts`。

## 目录结构

推荐部署结构如下：

```text
robot_head_bundle/
├── runtime/                         # 语音识别运行时和模型文件
│   ├── models/asr/model.int8.onnx
│   ├── models/asr/tokens.txt
│   ├── models/vad/silero_vad.onnx
│   └── sherpa/bin/...
└── robot_head_proto/
    ├── bpu/                         # BPU HBM 模型
    ├── config/                      # 语音控制命令映射
    ├── docs/                        # 项目记录文档
    ├── models/                      # 原始或中间模型文件
    ├── scripts/                     # 启动和测试脚本
    ├── src/                         # 主程序源码
    ├── ultralytics_yolo/            # RDK Model Zoo YOLO 运行代码
    └── README.md
```

`runtime/` 放在 `robot_head_proto/` 的同级目录。这样程序会自动找到语音识别所需的二进制文件和模型。

## 快速启动

在板端进入工程目录：

```bash
cd ~/robot_head_bundle/robot_head_proto
```

如果需要本机专属配置，可以复制一份环境变量模板：

```bash
cp .env.example .env
# 然后按实际情况修改 .env，例如串口、Dify 地址、TTS 配置等
```
启动 BPU 人脸跟踪 GUI：

```bash
bash scripts/start_bpu_face_gui.sh
```

脚本默认使用：

- 相机后端：`orbbec`
- 检测后端：`bpu`
- BPU 模型：`bpu/yolov8-face_nashe_640x640_nv12.hbm`
- 置信度阈值：`0.25`

如果串口不是 `/dev/ttyUSB0`，先查看设备：

```bash
ls -l /dev/ttyUSB*
```

然后手动指定串口启动：

```bash
python3 src/face_tracking_gui.py \
  --camera-backend orbbec \
  --detector-backend bpu \
  --bpu-model ./bpu/yolov8-face_nashe_640x640_nv12.hbm \
  --serial-port /dev/ttyUSB0 \
  --yolo-conf 0.25
```

## 语音和大模型

只启用语音识别：

```bash
python3 src/face_tracking_gui.py \
  --camera-backend orbbec \
  --detector-backend bpu \
  --bpu-model ./bpu/yolov8-face_nashe_640x640_nv12.hbm \
  --serial-port /dev/ttyUSB0 \
  --enable-voice
```

启用语音识别、Dify 对话和 TTS：

```bash
export DIFY_ENABLE=1
export DIFY_API_BASE="http://<dify-host>/v1"
export DIFY_API_KEY="app-你的Dify应用Key"
export DIFY_USER_ID="robot-head-001"

export TTS_ENABLE=1
export TTS_BACKEND=edge
export TTS_EDGE_VOICE=zh-CN-XiaoxiaoNeural

python3 src/face_tracking_gui.py \
  --camera-backend orbbec \
  --detector-backend bpu \
  --bpu-model ./bpu/yolov8-face_nashe_640x640_nv12.hbm \
  --serial-port /dev/ttyUSB0 \
  --enable-voice \
  --enable-dify \
  --enable-tts
```



## 常用测试

测试电机初始化、使能和松刹车：

```bash
python3 scripts/test_motor_init.py --port /dev/ttyUSB0 --ids 1,2
```

检查 Orbbec Python SDK：

```bash
python3 -c "import pyorbbecsdk; print('pyorbbecsdk ok')"
```

测试 Edge-TTS：

```bash
edge-tts --voice zh-CN-XiaoxiaoNeural --text "你好，我是机器人小助手。" --write-media /tmp/edge_tts.mp3
mpg123 -q /tmp/edge_tts.mp3
```

清理旧进程：

```bash
pkill -f face_tracking_gui.py || true
pkill -f sherpa-onnx-vad-microphone-offline-asr || true
pkill -f OrbbecViewer || true
```

## 常见问题

### 相机打不开

可能是 Orbbec Viewer 或旧程序占用了相机。先清理旧进程，再重新启动 GUI。

```bash
pkill -f OrbbecViewer || true
pkill -f face_tracking_gui.py || true
```

### 串口连接成功但电机不动

优先检查：

- 串口号是否正确。
- 电机供电是否稳定。
- 电机 ID 是否为 `1,2`。
- 是否有旧程序占用串口。
- 断电后等待一会儿再上电，避免驱动器处于异常保护状态。

### BPU 模型找不到

确认模型文件存在：

```bash
ls -lh bpu/yolov8-face_nashe_640x640_nv12.hbm
```

### Model Zoo 运行代码缺失

BPU YOLO 后处理依赖 `ultralytics_yolo/` 目录。该目录来自 RDK Model Zoo，不建议随便删除。

### 语音识别没有输出

确认 `runtime/` 与 `robot_head_proto/` 同级，并检查以下文件是否存在：

```bash
ls ../runtime/models/asr/model.int8.onnx
ls ../runtime/models/asr/tokens.txt
ls ../runtime/models/vad/silero_vad.onnx
ls ../runtime/sherpa/bin/sherpa-onnx-vad-microphone-offline-asr
```

## 关键文件

- `src/face_tracking_gui.py`：GUI、相机、BPU 检测、电机控制、语音入口。
- `src/voice_head_control.py`：语音控制相关逻辑。
- `config/voice_command_map.json`：语音文本到控制命令的映射。
- `scripts/start_bpu_face_gui.sh`：默认 BPU 人脸跟踪启动脚本。
- `scripts/test_motor_init.py`：电机初始化和松刹车测试脚本。
- `bpu/yolov8-face_nashe_640x640_nv12.hbm`：当前成功部署的 S100 BPU 人脸检测模型。

## 开发备注

`.hbm` 是地瓜 / 地平线 BPU 可加载的模型格式。当前成功路线是：

```text
yolov8-face.pt -> Model Zoo 导出 ONNX -> hb_compile 编译 -> yolov8-face_nashe_640x640_nv12.hbm -> 板端 Model Zoo Runtime 推理
```

如果后续要重新转换模型，优先沿用 `ultralytics_yolo/x86/export_monkey_patch.py` 和 `ultralytics_yolo/x86/mapper.py` 这条 Model Zoo 流程，不建议直接套普通 Ultralytics ONNX 去编译。

