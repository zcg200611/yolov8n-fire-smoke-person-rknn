# RKNN INT8 转换说明

当前部署目标：YOLOv8n 三类模型 `fire / smoke / person`，输入 `320x320`，目标平台 `rv1106`。

## 1. 准备 320 ONNX

推荐使用当前最佳 416 权重导出 320 ONNX：

```powershell
py -c "from ultralytics import YOLO; YOLO('models/person_fire_smoke_yolov8n_416_best.pt').export(format='onnx', imgsz=320, opset=12, simplify=True, dynamic=False)"
```

整理后的文件名：

```text
models/person_fire_smoke_yolov8n_320_best.onnx
```

期望 ONNX 形状：

```text
input:  [1, 3, 320, 320]
output: [1, 7, 2100]
```

输出通道 `7 = 4 bbox + 3 classes`。

## 2. 准备 INT8 校准图

推荐生成 70 张校准图：

- 60 张同时包含 `fire/smoke/person`
- 10 张不包含三类目标的负样本

```powershell
py tools\select_rknn_calibration_images.py `
  --split-file datasets\person_fire_smoke_autoperson\train.txt `
  --output-dir datasets\rknn_calibration\person_fire_smoke_mix70 `
  --output-list configs\rknn_calibration.txt `
  --all-class-count 60 `
  --negative-count 10
```

生成结果：

- 图片目录：`datasets/rknn_calibration/person_fire_smoke_mix70`
- RKNN 校准列表：`configs/rknn_calibration.txt`
- 明细文件：`datasets/rknn_calibration/person_fire_smoke_mix70/manifest.txt`

`configs/rknn_calibration.txt` 通常包含本机绝对路径，不建议提交到 GitHub。

## 3. Linux / WSL / Docker 中安装 RKNN 环境

Windows 训练环境通常不能直接安装 `rknn-toolkit2`，建议在 Linux、WSL 或 Docker 中转换：

```bash
python3 -m venv .venv-rknn
source .venv-rknn/bin/activate
pip install -U pip
pip install -r requirements-rknn-linux.txt
```

## 4. 转换 RV1106 INT8 RKNN

```bash
python tools/convert_onnx_to_rknn_int8.py \
  --onnx models/person_fire_smoke_yolov8n_320_best.onnx \
  --output models/person_fire_smoke_yolov8n_320_rv1106_int8.rknn \
  --dataset configs/rknn_calibration.txt \
  --target-platform rv1106
```

`tools/convert_onnx_to_rknn_int8.py` 当前配置：

```python
mean_values=[[0, 0, 0]]
std_values=[[255, 255, 255]]
```

这对应 YOLO/Ultralytics 常见输入归一化：像素值除以 `255`。

## 5. RV1106 板端后处理必须一致

类别顺序：

```text
0 fire
1 smoke
2 person
```

不要沿用 COCO demo 的类别表。COCO 通常是 `0 person`，会导致板端显示或过滤逻辑错误。

建议初始阈值：

```text
conf_threshold = 0.15 ~ 0.25
nms_threshold = 0.45
```

如果只识别 person，优先检查：

1. 后处理是否写死只保留 `class_id == 0` 或只显示 person。
2. 类别名数组是否仍是 COCO 顺序。
3. 输入是否为 RGB，而不是 BGR。
4. 是否使用与训练一致的 letterbox 到 `320x320`。
5. 是否重复做了 `/255`，或者完全没有做 `/255`。
6. RKNN 转换是否确实使用 `--target-platform rv1106`。

## 6. 320 精度参考

320 验证结果：

| class | precision | recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| all | 0.777 | 0.640 | 0.729 | 0.483 |
| fire | 0.708 | 0.572 | 0.651 | 0.367 |
| smoke | 0.820 | 0.681 | 0.773 | 0.530 |
| person | 0.803 | 0.669 | 0.762 | 0.551 |

结论：320 会比 416 掉点，但不会让 fire/smoke 完全失效。板端完全测不出 fire/smoke 时，应优先排查部署链路。
