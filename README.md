# Fire / Smoke / Person YOLOv8n

轻量三类目标检测项目，用 YOLOv8n 检测：

- `0 fire`
- `1 smoke`
- `2 person`

当前主要产物是 `416x416` 训练模型和面向 RV1106 的 `320x320` ONNX / RKNN INT8 部署流程。

## 项目结构

```text
.
|-- configs/                  # 数据集和量化配置示例，本机绝对路径配置不建议提交
|-- docs/                     # 预留文档目录
|-- tools/                    # 数据准备、训练、导出、RKNN 转换脚本
|-- models/                   # 本地模型产物目录，权重/ONNX/RKNN 不提交
|-- datasets/                 # 本地数据集目录，不提交
|-- runs/                     # Ultralytics 训练/验证输出，不提交
|-- PROJECT_LOG.md            # 训练过程、指标和部署结论
|-- RKNN_CONVERT.md           # RKNN INT8 转换说明
|-- requirements-train.txt    # 训练/ONNX 导出依赖
`-- requirements-rknn-linux.txt
```

## 环境

训练和 ONNX 导出：

```powershell
py -m venv .venv
.\.venv\Scripts\activate
pip install -U pip
pip install -r requirements-train.txt
```

RKNN 转换建议在 Linux、WSL 或 Docker 中运行：

```bash
python3 -m venv .venv-rknn
source .venv-rknn/bin/activate
pip install -U pip
pip install -r requirements-rknn-linux.txt
```

## 数据准备

本项目的最终训练集是 FASDD fire/smoke + COCO person，并对 FASDD 图片补充 person 伪标签。

常用脚本：

```powershell
py tools\download_coco_person_yolo.py --output datasets\coco_person --split train2017 --max-images 20000 --class-id 0
py tools\prepare_person_fire_smoke_yolo.py
py tools\add_person_pseudo_labels.py
py tools\create_fire_oversample_dataset.py --class-id 0 --extra-copies 1
```

最终训练 YAML：

```text
datasets/person_fire_smoke_autoperson/person_fire_smoke_autoperson_firex2.yaml
```

## 训练

当前最佳 416 训练命令对应配置：

```powershell
py tools\train_yolov8n.py `
  --data datasets\person_fire_smoke_autoperson\person_fire_smoke_autoperson_firex2.yaml `
  --model models\person_fire_smoke_yolov8n_416_best.pt `
  --epochs 10 `
  --imgsz 416 `
  --batch 32 `
  --workers 2 `
  --device 0 `
  --project runs/detect/runs `
  --name person_fire_smoke_yolov8n_416_firex2_lowlr_e10 `
  --optimizer SGD `
  --lr0 0.0005 `
  --lrf 0.2 `
  --mosaic 0.1 `
  --close-mosaic 5 `
  --hsv-h 0.005 `
  --hsv-s 0.4 `
  --hsv-v 0.25 `
  --erasing 0.05 `
  --export-onnx
```

## 当前指标

416 最佳模型：

| class | precision | recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| all | 0.778 | 0.670 | 0.757 | 0.517 |
| fire | 0.717 | 0.596 | 0.683 | 0.391 |
| smoke | 0.827 | 0.686 | 0.787 | 0.555 |
| person | 0.789 | 0.729 | 0.801 | 0.606 |

320 导出模型：

| class | precision | recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| all | 0.777 | 0.640 | 0.729 | 0.483 |
| fire | 0.708 | 0.572 | 0.651 | 0.367 |
| smoke | 0.820 | 0.681 | 0.773 | 0.530 |
| person | 0.803 | 0.669 | 0.762 | 0.551 |

320 相比 416 会掉点，但不会导致 fire/smoke 完全不可识别。若板端只识别 person，优先排查类别映射、后处理过滤、阈值、预处理和 RKNN 量化。

## ONNX / RKNN

320 ONNX 导出示例：

```powershell
py -c "from ultralytics import YOLO; YOLO('models/person_fire_smoke_yolov8n_416_best.pt').export(format='onnx', imgsz=320, opset=12, simplify=True, dynamic=False)"
```

RKNN INT8 校准图生成：

```powershell
py tools\select_rknn_calibration_images.py `
  --split-file datasets\person_fire_smoke_autoperson\train.txt `
  --output-dir datasets\rknn_calibration\person_fire_smoke_mix70 `
  --output-list configs\rknn_calibration.txt `
  --all-class-count 60 `
  --negative-count 10
```

RV1106 转换示例：

```bash
python tools/convert_onnx_to_rknn_int8.py \
  --onnx models/person_fire_smoke_yolov8n_320_best.onnx \
  --output models/person_fire_smoke_yolov8n_320_rv1106_int8.rknn \
  --dataset configs/rknn_calibration.txt \
  --target-platform rv1106
```

## GitHub 上传说明

默认不提交以下内容：

- 数据集：`datasets/`, `FASDD_CV/`
- 训练输出：`runs/`
- 虚拟环境：`.venv/`
- 模型产物：`*.pt`, `*.onnx`, `*.rknn`
- 本机绝对路径配置和校准列表

如果需要发布模型，建议使用 GitHub Releases 或外部对象存储，并在 README 中写明下载地址和 SHA256。

更多训练过程和部署排查见 [PROJECT_LOG.md](PROJECT_LOG.md) 和 [RKNN_CONVERT.md](RKNN_CONVERT.md)。
