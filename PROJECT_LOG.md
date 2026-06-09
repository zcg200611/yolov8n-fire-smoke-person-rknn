# 项目日志：person / fire / smoke YOLOv8n

日期：2026-06-09

## 目标

训练一个轻量三类 YOLOv8n 检测模型，用于识别：

- `0 fire`
- `1 smoke`
- `2 person`

部署目标包含 Rockchip RV1106，当前重点是 `320x320` ONNX -> RKNN INT8。

## 数据集处理

原始 fire/smoke 数据集中有不少“图中有人但没有 person 标注”的图片。直接混入 COCO person 数据会导致这些人被当作背景学习，影响 person 类效果。

已完成的数据处理流程：

1. 下载 COCO person 图片并转 YOLO 标签：`tools/download_coco_person_yolo.py`
2. 合并 FASDD fire/smoke 与 COCO person：`tools/prepare_person_fire_smoke_yolo.py`
3. 用 COCO person 检测器给 FASDD 图片补 person 伪标签：`tools/add_person_pseudo_labels.py`
4. 对 fire 图片做训练集过采样：`tools/create_fire_oversample_dataset.py`

最终训练配置：

- 数据集：`datasets/person_fire_smoke_autoperson/person_fire_smoke_autoperson_firex2.yaml`
- 类别顺序：`0 fire`, `1 smoke`, `2 person`
- fire 过采样训练列表：`datasets/person_fire_smoke_autoperson/train_firex2.txt`

## 当前最佳 416 模型

训练 run：

`runs/detect/runs/person_fire_smoke_yolov8n_416_firex2_lowlr_e10`

正式模型产物：

- `models/person_fire_smoke_yolov8n_416_best.pt`
- `models/person_fire_smoke_yolov8n_416_best.onnx`

ONNX 形状：

- 输入：`[1, 3, 416, 416]`
- 输出：`[1, 7, 3549]`
- 输出通道说明：`4 bbox + 3 classes = 7`

416 验证结果：

| class | images | instances | precision | recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 34463 | 76694 | 0.778 | 0.670 | 0.757 | 0.517 |
| fire | 10900 | 24730 | 0.717 | 0.596 | 0.683 | 0.391 |
| smoke | 14521 | 17823 | 0.827 | 0.686 | 0.787 | 0.555 |
| person | 11412 | 34141 | 0.789 | 0.729 | 0.801 | 0.606 |

结论：

- 对 YOLOv8n 来说，三类模型整体可用。
- `smoke` 和 `person` 表现较好。
- `fire` 仍是短板，主要问题是小火焰、远距离火焰、复杂光照和定位质量。

## 320 导出和验证

由于 RV1106 侧内存压力较大，已从 416 最佳权重导出 320 ONNX：

- `models/person_fire_smoke_yolov8n_320_best.onnx`

ONNX 形状：

- 输入：`[1, 3, 320, 320]`
- 输出：`[1, 7, 2100]`

320 验证结果：

| class | images | instances | precision | recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 34463 | 76694 | 0.777 | 0.640 | 0.729 | 0.483 |
| fire | 10900 | 24730 | 0.708 | 0.572 | 0.651 | 0.367 |
| smoke | 14521 | 17823 | 0.820 | 0.681 | 0.773 | 0.530 |
| person | 11412 | 34141 | 0.803 | 0.669 | 0.762 | 0.551 |

相对 416：

- all `mAP50`: `0.757 -> 0.729`
- all `mAP50-95`: `0.517 -> 0.483`
- fire `mAP50`: `0.683 -> 0.651`
- fire `recall`: `0.596 -> 0.572`
- person `mAP50-95`: `0.606 -> 0.551`

结论：

- 320 不会导致 fire/smoke 完全不可识别，但精度下降明显。
- 输入面积从 416 降到 320 后，计算和中间激活约减少 41%。
- ONNX 文件体积变化不大是正常现象，因为权重数量没有变；320 的收益主要是运行时内存和计算量。

## RKNN INT8 校准集

已整理一组用于 RKNN INT8 量化的校准图：

- 60 张同时包含 `fire/smoke/person` 三类目标的图片
- 10 张不包含三类目标的负样本
- 共 70 张

本地目录：

`datasets/rknn_calibration/person_fire_smoke_all3_50`

推荐用脚本重新生成，避免提交本机绝对路径：

```powershell
py tools\select_rknn_calibration_images.py `
  --split-file datasets\person_fire_smoke_autoperson\train.txt `
  --output-dir datasets\rknn_calibration\person_fire_smoke_mix70 `
  --output-list configs\rknn_calibration.txt `
  --all-class-count 60 `
  --negative-count 10
```

## RV1106 部署注意事项

当前模型类别顺序必须保持：

```text
0 fire
1 smoke
2 person
```

如果 RV1106 上只能识别 person，优先排查：

1. 板端后处理是否仍按 COCO 顺序解释类别，例如把 `0` 当成 person。
2. 后处理是否写死只保留某个 class id。
3. 置信度阈值是否过高。建议先用 `0.15 ~ 0.25` 验证 fire/smoke。
4. 输入预处理是否一致：RGB、`/255`、letterbox 到 `320x320`。
5. RKNN 量化是否使用 `target-platform=rv1106` 和覆盖三类的校准集。

## 有效训练记录

### 基础三类模型

Run：

`runs/detect/runs/person_fire_smoke_yolov8n_416_e15`

结果：完成 15 轮，三类可检测，但 person 类受到 FASDD 未标注人的背景污染影响。

### 补 person 伪标签后微调

Run：

`runs/detect/runs/person_fire_smoke_yolov8n_416_autoperson_e10_b16w0`

结果：person 指标明显改善，是后续训练基础。

### 快速续训 10 轮

Run：

`runs/detect/runs/person_fire_smoke_yolov8n_416_autoperson_plus10_fast_b32w2`

配置：

- `imgsz=416`
- `batch=32`
- `workers=2`
- `optimizer=SGD`
- `lr0=0.001`
- `lrf=0.2`
- `mosaic=0.15`
- `close_mosaic=3`

结果：

- all `mAP50`: `0.747 -> 0.752`
- all `mAP50-95`: `0.506 -> 0.513`
- fire `mAP50`: `0.671 -> 0.674`
- person `mAP50-95`: `0.589 -> 0.601`

### firex2 低学习率续训

Run：

`runs/detect/runs/person_fire_smoke_yolov8n_416_firex2_lowlr_e10`

配置：

- 起点：`models/person_fire_smoke_yolov8n_416_best.pt`
- `epochs=10`
- `imgsz=416`
- `batch=32`
- `workers=2`
- `optimizer=SGD`
- `lr0=0.0005`
- `lrf=0.2`
- `mosaic=0.1`
- `close_mosaic=5`
- `hsv_h=0.005`
- `hsv_s=0.4`
- `hsv_v=0.25`
- `erasing=0.05`

结果：

- fire `recall`: `0.581 -> 0.596`
- fire `mAP50`: `0.674 -> 0.683`
- fire `mAP50-95`: `0.385 -> 0.391`

这是当前 416 最佳模型。

## 后续建议

- 若继续优化部署，优先确认 RV1106 后处理和预处理，而不是立刻重训。
- 若继续提升精度，可尝试 `352` 或 `384` 输入作为内存和精度折中。
- 若继续训练 fire，建议补充高质量 hard cases：小火焰、远距离火焰、夜间火焰、强光负样本。
- GitHub 仓库不要提交 `datasets/`, `runs/`, `.venv/`, `*.pt`, `*.onnx`, `*.rknn`。
