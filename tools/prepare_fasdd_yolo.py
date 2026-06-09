from __future__ import annotations

import argparse
import shutil
from pathlib import Path


NAMES = ["fire", "smoke"]
SPLITS = ["train", "val", "test"]


def read_image_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def resolve_dataset_image(dataset_root: Path, item: str) -> Path:
    normalized = item.replace("\\", "/")
    if normalized.startswith("./"):
        normalized = normalized[2:]
    return (dataset_root / normalized).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare FASDD_CV for Ultralytics YOLO training.")
    parser.add_argument("--dataset-root", default="FASDD_CV", help="Path to FASDD_CV dataset root.")
    parser.add_argument("--out-yaml", default="configs/fire_smoke_fasdd.yaml", help="Output dataset YAML path.")
    parser.add_argument("--copy-labels", action="store_true", help="Copy labels instead of creating hard links.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    yolo_root = dataset_root / "annotations" / "YOLO_CV"
    source_labels = yolo_root / "labels"
    target_labels = dataset_root / "labels"
    out_yaml = Path(args.out_yaml).resolve()

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    if not source_labels.exists():
        raise FileNotFoundError(f"YOLO label directory not found: {source_labels}")

    target_labels.mkdir(parents=True, exist_ok=True)

    for label_path in source_labels.glob("*.txt"):
        target = target_labels / label_path.name
        if target.exists():
            continue
        if args.copy_labels:
            shutil.copy2(label_path, target)
        else:
            try:
                target.hardlink_to(label_path)
            except OSError:
                shutil.copy2(label_path, target)

    split_files: dict[str, Path] = {}
    all_images: list[Path] = []
    for split in SPLITS:
        src = yolo_root / f"{split}.txt"
        dst = yolo_root / f"{split}_abs.txt"
        images = [resolve_dataset_image(dataset_root, item) for item in read_image_list(src)]
        missing_images = [str(path) for path in images if not path.exists()]
        if missing_images:
            sample = "\n".join(missing_images[:10])
            raise FileNotFoundError(f"{len(missing_images)} images listed in {src} were not found. Sample:\n{sample}")
        dst.write_text("\n".join(str(path).replace("\\", "/") for path in images) + "\n", encoding="utf-8")
        split_files[split] = dst
        all_images.extend(images)

    # Negative samples need empty label files so Ultralytics treats them as backgrounds,
    # instead of reporting them as missing annotations.
    created_empty = 0
    for image_path in all_images:
        label_path = target_labels / f"{image_path.stem}.txt"
        if not label_path.exists():
            label_path.write_text("", encoding="utf-8")
            created_empty += 1

    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    yaml_text = "\n".join(
        [
            f"path: {dataset_root.as_posix()}",
            f"train: {split_files['train'].as_posix()}",
            f"val: {split_files['val'].as_posix()}",
            f"test: {split_files['test'].as_posix()}",
            "names:",
            *[f"  {idx}: {name}" for idx, name in enumerate(NAMES)],
            "",
        ]
    )
    out_yaml.write_text(yaml_text, encoding="utf-8")

    print(f"Prepared labels: {target_labels}")
    print(f"Created empty negative labels: {created_empty}")
    print(f"Wrote dataset YAML: {out_yaml}")


if __name__ == "__main__":
    main()
