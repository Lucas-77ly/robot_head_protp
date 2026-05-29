# S100 BPU 人脸模型转换成功留痕

日期：2026-05-27

## 目标

将已有的人脸检测模型 `yolov8-face.pt` 转换为 S100 BPU 可运行的 `.hbm` 模型，并接入现有 `face_tracking_gui.py`，实现实时人脸检测和云台跟踪。

## 最终结论

转换成功，板端实时运行成功。

最终可用链路：

```text
yolov8-face.pt
-> Model Zoo monkey patch 导出 6 输出 ONNX
-> hb_compile 编译为 S100 nash-e nv12 HBM
-> 板端 Model Zoo runtime 推理
-> face_tracking_gui.py 实时接入
-> 云台控制闭环
```

板端实测：

```text
backend=bpu CAP=29.8fps DET=29.8fps
cap->det 约 26ms
```

说明 BPU 检测基本跑满 30fps，相机采集、BPU 推理、GUI 显示和云台控制链路均已打通。

## 使用的关键资源

工作目录：

```bash
/mnt/e/s100_bpu_work
```

Model Zoo 目录：

```bash
/mnt/e/rdk_model_zoo_s/samples/Vision/ultralytics_yolo
```

原始模型：

```bash
/mnt/e/s100_bpu_work/yolov8-face.pt
```

最终 HBM：

```bash
/mnt/e/s100_bpu_work/model_zoo_face/yolov8-face_nashe_640x640_nv12.hbm
```

板端部署位置：

```bash
~/robot_head_bundle/robot_head_proto/bpu/yolov8-face_nashe_640x640_nv12.hbm
```

## 正确转换流程

### 1. 使用 Model Zoo 导出 6 输出 ONNX

进入 Model Zoo YOLO 目录：

```bash
cd /mnt/e/rdk_model_zoo_s/samples/Vision/ultralytics_yolo
source /mnt/e/s100_bpu_work/.venv/bin/activate
```

导出 ONNX：

```bash
python x86/export_monkey_patch.py --pt /mnt/e/s100_bpu_work/yolov8-face.pt --optse 19
```

成功标志：

```text
[Cauchy] Replaced Detect_forward
output shape(s) ((1, 80, 80, 1), (1, 80, 80, 64), (1, 40, 40, 1), (1, 40, 40, 64), (1, 20, 20, 1), (1, 20, 20, 64))
ONNX: export success
```

检查 ONNX 输出：

```bash
python - <<'PY'
import onnx
p="/mnt/e/s100_bpu_work/yolov8-face.onnx"
m=onnx.load(p)
print("outputs:", len(m.graph.output))
for o in m.graph.output:
    print(o.name)
PY
```

成功标志：

```text
outputs: 6
```

### 2. 使用 Model Zoo mapper 编译 HBM

进入 Docker：

```bash
cd /mnt/e/rdk_model_zoo_s/samples/Vision/ultralytics_yolo

docker run -it --rm \
  -v /mnt/e:/mnt/e \
  -w /mnt/e/rdk_model_zoo_s/samples/Vision/ultralytics_yolo \
  ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0 \
  /bin/bash
```

编译：

```bash
python3 x86/mapper.py \
  --onnx /mnt/e/s100_bpu_work/yolov8-face.onnx \
  --cal-images /mnt/e/s100_bpu_work/calib \
  --output-dir /mnt/e/s100_bpu_work/model_zoo_face \
  --march nash-e \
  --quantized int8 \
  --jobs 8 \
  --cal-sample-num 50
```

检查生成结果：

```bash
find /mnt/e/s100_bpu_work/model_zoo_face -name "*.hbm" -ls
```

成功产物：

```bash
/mnt/e/s100_bpu_work/model_zoo_face/yolov8-face_nashe_640x640_nv12.hbm
```

## 板端部署验证

### 1. 上传 HBM

```bash
scp /mnt/e/s100_bpu_work/model_zoo_face/yolov8-face_nashe_640x640_nv12.hbm \
sunrise@192.168.1.127:~/robot_head_bundle/robot_head_proto/bpu/
```

### 2. 上传 Model Zoo YOLO demo 目录

```bash
cd /mnt/e/rdk_model_zoo_s/samples/Vision
scp -r ultralytics_yolo sunrise@192.168.1.127:~/robot_head_bundle/robot_head_proto/
```

### 3. 静态图片验证

板端执行：

```bash
cd ~/robot_head_bundle/robot_head_proto/ultralytics_yolo

python3 -m py.rdk_yolo_app \
  --model-path ~/robot_head_bundle/robot_head_proto/bpu/yolov8-face_nashe_640x640_nv12.hbm \
  --source ~/robot_head_bundle/robot_head_proto/test_face.jpg \
  --workspace face_test \
  --yolo-type yolov8 \
  --model-type detect \
  --classes-num 1 \
  --score-thres 0.25
```

成功标志：

```text
YOLO Type: yolov8, Model Type: detect, init success.
inference: 100%
```

结果图：

```bash
~/robot_head_bundle/robot_head_proto/ultralytics_yolo/face_test/test_face.jpg_result.jpg
```

静态图验证结果：人脸框正常，置信度约 `0.87`。

## GUI 接入方式

`face_tracking_gui.py` 中 BPU 后端优先加载 Model Zoo 检测器：

```text
ultralytics_yolo/py/models/ultralytics_YOLO_Detect.py
ultralytics_yolo/py/runtime/rdk_yolo_runtime.py
```

启动命令：

```bash
cd ~/robot_head_bundle/robot_head_proto

python3 src/face_tracking_gui.py \
  --camera-backend orbbec \
  --detector-backend bpu \
  --bpu-model ~/robot_head_bundle/robot_head_proto/bpu/yolov8-face_nashe_640x640_nv12.hbm \
  --yolo-conf 0.25
```

也可以使用脚本启动：

```bash
cd ~/robot_head_bundle/robot_head_proto
bash scripts/start_bpu_face_gui.sh
```

成功日志：

```text
[BPU] Model Zoo 检测后端已就绪
[BPU] Model Zoo 目录: /home/sunrise/robot_head_bundle/robot_head_proto/ultralytics_yolo
[BPU] 可调用方法: end2end_forward, forward, postProcess, preprocess_yuv420sp, preprocess_yuv420sp_planes
```

实时运行结果：

```text
[性能] backend=bpu CAP=29.8fps DET=29.8fps
```

## 后续固化建议

1. 将启动命令整理成脚本，避免每次手动输入。
2. 默认 BPU 模型路径切换为 `yolov8-face_nashe_640x640_nv12.hbm`。
3. 保留 Model Zoo 目录作为板端 BPU YOLO runtime 依赖。
4. 继续调参 `--yolo-conf`、死区、平滑系数和云台发送阈值，优化跟踪手感。
