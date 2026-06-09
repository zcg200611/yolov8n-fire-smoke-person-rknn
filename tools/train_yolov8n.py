from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8n on the fire/smoke FASDD_CV dataset.")
    parser.add_argument("--data", default="configs/fire_smoke_fasdd.yaml", help="Ultralytics dataset YAML.")
    parser.add_argument("--model", default="yolov8n.pt", help="Initial YOLO model or checkpoint.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="CUDA device id, 'cpu', or other Ultralytics device value.")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="fire_smoke_yolov8n")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--export-onnx", action="store_true", help="Export best.pt to ONNX after training.")
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--lr0", type=float, default=None, help="Initial learning rate override.")
    parser.add_argument("--lrf", type=float, default=None, help="Final learning rate factor override.")
    parser.add_argument("--warmup-epochs", type=float, default=None, help="Warmup epochs override.")
    parser.add_argument("--warmup-bias-lr", type=float, default=None, help="Warmup bias learning rate override.")
    parser.add_argument("--optimizer", default=None, help="Optimizer override, e.g. SGD, AdamW, or auto.")
    parser.add_argument("--cos-lr", action="store_true", help="Use cosine learning rate schedule.")
    parser.add_argument("--close-mosaic", type=int, default=None, help="Disable mosaic for the last N epochs.")
    parser.add_argument("--mosaic", type=float, default=None, help="Mosaic augmentation probability.")
    parser.add_argument("--mixup", type=float, default=None, help="MixUp augmentation probability.")
    parser.add_argument("--erasing", type=float, default=None, help="Random erasing augmentation probability.")
    parser.add_argument("--hsv-h", type=float, default=None, help="HSV hue augmentation gain.")
    parser.add_argument("--hsv-s", type=float, default=None, help="HSV saturation augmentation gain.")
    parser.add_argument("--hsv-v", type=float, default=None, help="HSV value augmentation gain.")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        workers=args.workers,
        patience=args.patience,
        pretrained=True,
    )
    optional_overrides = {
        "lr0": args.lr0,
        "lrf": args.lrf,
        "warmup_epochs": args.warmup_epochs,
        "warmup_bias_lr": args.warmup_bias_lr,
        "optimizer": args.optimizer,
        "close_mosaic": args.close_mosaic,
        "mosaic": args.mosaic,
        "mixup": args.mixup,
        "erasing": args.erasing,
        "hsv_h": args.hsv_h,
        "hsv_s": args.hsv_s,
        "hsv_v": args.hsv_v,
    }
    train_kwargs.update({key: value for key, value in optional_overrides.items() if value is not None})
    if args.cos_lr:
        train_kwargs["cos_lr"] = True

    results = model.train(**train_kwargs)

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    print(f"Best checkpoint: {best_pt}")

    if args.export_onnx:
        exported = YOLO(str(best_pt)).export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=True,
            dynamic=False,
        )
        print(f"Exported ONNX: {exported}")


if __name__ == "__main__":
    main()
