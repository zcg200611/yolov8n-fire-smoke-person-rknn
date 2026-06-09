from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert YOLO ONNX to RKNN INT8 with rknn-toolkit2.")
    parser.add_argument("--onnx", required=True, help="Input ONNX model path.")
    parser.add_argument("--output", default="models/fire_smoke_yolov8n_fast_int8.rknn")
    parser.add_argument("--dataset", default="configs/rknn_calibration.txt", help="Calibration image list.")
    parser.add_argument("--target-platform", default="rk3588", help="Example: rk3566, rk3568, rk3588, rv1106.")
    parser.add_argument("--do-quantization", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    from rknn.api import RKNN

    onnx_path = Path(args.onnx).resolve()
    output_path = Path(args.output).resolve()
    dataset_path = Path(args.dataset).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")
    if args.do_quantization and not dataset_path.exists():
        raise FileNotFoundError(f"Calibration dataset file not found: {dataset_path}")

    rknn = RKNN(verbose=True)
    try:
        ret = rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform=args.target_platform,
        )
        if ret != 0:
            raise RuntimeError(f"RKNN config failed: {ret}")

        ret = rknn.load_onnx(model=str(onnx_path))
        if ret != 0:
            raise RuntimeError(f"RKNN load_onnx failed: {ret}")

        ret = rknn.build(do_quantization=args.do_quantization, dataset=str(dataset_path))
        if ret != 0:
            raise RuntimeError(f"RKNN build failed: {ret}")

        ret = rknn.export_rknn(str(output_path))
        if ret != 0:
            raise RuntimeError(f"RKNN export failed: {ret}")

        print(f"Exported RKNN: {output_path}")
    finally:
        rknn.release()


if __name__ == "__main__":
    main()
