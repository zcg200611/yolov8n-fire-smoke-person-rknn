from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create RKNN calibration image list from prepared YOLO split file.")
    parser.add_argument("--split-file", default="FASDD_CV/annotations/YOLO_CV/train_abs.txt")
    parser.add_argument("--output", default="configs/rknn_calibration.txt")
    parser.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()

    split_file = Path(args.split_file).resolve()
    output = Path(args.output).resolve()
    images = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not images:
        raise RuntimeError(f"No images found in {split_file}")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(images[: args.limit]) + "\n", encoding="utf-8")
    print(f"Wrote {min(len(images), args.limit)} calibration images to {output}")


if __name__ == "__main__":
    main()
