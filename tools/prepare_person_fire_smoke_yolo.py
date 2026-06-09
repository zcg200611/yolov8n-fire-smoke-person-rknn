from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def read_lines(path: Path) -> list[str]:
    return [line.strip().lstrip("\ufeff") for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def label_path_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    try:
        idx = parts.index("images")
    except ValueError as exc:
        raise ValueError(f"Cannot infer label path from image path without images segment: {image_path}") from exc
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def remap_person_split(source_list: Path, out_dir: Path, split_name: str, class_id: int) -> list[str]:
    out_images = out_dir / "images" / split_name
    out_labels = out_dir / "labels" / split_name
    remapped_images: list[str] = []

    for image_text in read_lines(source_list):
        src_image = Path(image_text)
        src_label = label_path_for_image(src_image)
        dst_image = out_images / src_image.name
        dst_label = out_labels / src_label.name

        if not src_image.exists():
            raise FileNotFoundError(src_image)
        if not src_label.exists():
            raise FileNotFoundError(src_label)

        hardlink_or_copy(src_image, dst_image)

        remapped: list[str] = []
        for line in src_label.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            parts[0] = str(class_id)
            remapped.append(" ".join(parts))
        dst_label.parent.mkdir(parents=True, exist_ok=True)
        dst_label.write_text("\n".join(remapped) + ("\n" if remapped else ""), encoding="utf-8")
        remapped_images.append(dst_image.as_posix())

    return remapped_images


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a combined YOLO dataset for fire, smoke, and person.")
    parser.add_argument("--out-dir", default="datasets/person_fire_smoke")
    parser.add_argument("--fasdd-train", default="FASDD_CV/annotations/YOLO_CV/train_abs.txt")
    parser.add_argument("--fasdd-val", default="FASDD_CV/annotations/YOLO_CV/val_abs.txt")
    parser.add_argument("--fasdd-test", default="FASDD_CV/annotations/YOLO_CV/test_abs.txt")
    parser.add_argument("--person-train", default="datasets/coco_person/train2017_person_train.txt")
    parser.add_argument("--person-val", default="datasets/coco_person/val2017_person.txt")
    parser.add_argument("--person-test", default="datasets/coco_person/train2017_person_test.txt")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    splits = {
        "train": (
            read_lines(Path(args.fasdd_train)),
            remap_person_split(Path(args.person_train), out_dir, "coco_train2017", 2),
        ),
        "val": (
            read_lines(Path(args.fasdd_val)),
            remap_person_split(Path(args.person_val), out_dir, "coco_val2017", 2),
        ),
        "test": (
            read_lines(Path(args.fasdd_test)),
            remap_person_split(Path(args.person_test), out_dir, "coco_test2017", 2),
        ),
    }

    for split, (fasdd_images, person_images) in splits.items():
        write_lines(out_dir / f"{split}.txt", fasdd_images + person_images)

    yaml_text = "\n".join(
        [
            f"path: {out_dir.as_posix()}",
            f"train: {(out_dir / 'train.txt').as_posix()}",
            f"val: {(out_dir / 'val.txt').as_posix()}",
            f"test: {(out_dir / 'test.txt').as_posix()}",
            "names:",
            "  0: fire",
            "  1: smoke",
            "  2: person",
            "",
        ]
    )
    (out_dir / "person_fire_smoke.yaml").write_text(yaml_text, encoding="utf-8")

    for split, (fasdd_images, person_images) in splits.items():
        print(f"{split}: FASDD={len(fasdd_images)}, person={len(person_images)}, total={len(fasdd_images) + len(person_images)}")
    print(f"Dataset YAML: {out_dir / 'person_fire_smoke.yaml'}")


if __name__ == "__main__":
    main()
