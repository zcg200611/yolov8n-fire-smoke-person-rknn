from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Iterable


CLASS_NAMES = {
    0: "fire",
    1: "smoke",
    2: "person",
}


def read_lines(path: Path) -> list[str]:
    return [line.strip().lstrip("\ufeff") for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_lines(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def label_path_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    try:
        idx = parts.index("images")
    except ValueError as exc:
        raise ValueError(f"Cannot infer label path from image path without an images segment: {image_path}") from exc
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


def chunked(items: list[Path], size: int) -> Iterable[list[Path]]:
    for index in range(0, len(items), size):
        yield items[index : index + size]


def is_fasdd_image(path: Path) -> bool:
    normalized = path.as_posix().lower()
    return "/fasdd_cv/images/" in normalized


def image_subdir(src_image: Path, split: str) -> str:
    if is_fasdd_image(src_image):
        return f"fasdd_{split}"
    parent = src_image.parent.name
    if parent:
        return parent
    return split


def copy_base_label(src_label: Path, dst_label: Path) -> list[str]:
    if src_label.exists():
        lines = [line.strip() for line in src_label.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        lines = []
    dst_label.parent.mkdir(parents=True, exist_ok=True)
    dst_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return lines


def append_person_boxes(dst_label: Path, person_lines: list[str]) -> None:
    if not person_lines:
        return
    existing = [line.strip() for line in dst_label.read_text(encoding="utf-8").splitlines() if line.strip()] if dst_label.exists() else []
    existing.extend(person_lines)
    dst_label.write_text("\n".join(existing) + "\n", encoding="utf-8")


def result_to_yolo_person_lines(result, class_id: int) -> list[str]:
    if result.boxes is None or len(result.boxes) == 0:
        return []
    xywhn = result.boxes.xywhn.cpu().numpy()
    return [f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in xywhn]


def prepare_static_image(src_image: Path, out_dir: Path, split: str) -> tuple[str, Path]:
    subdir = image_subdir(src_image, split)
    dst_image = out_dir / "images" / subdir / src_image.name
    dst_label = out_dir / "labels" / subdir / f"{src_image.stem}.txt"
    hardlink_or_copy(src_image, dst_image)
    copy_base_label(label_path_for_image(src_image), dst_label)
    return dst_image.as_posix(), dst_label


def process_split(
    model,
    source_list: Path,
    out_dir: Path,
    split: str,
    imgsz: int,
    batch: int,
    conf: float,
    iou: float,
    device: str,
    limit: int | None,
) -> tuple[int, int, int]:
    source_images = [Path(line).resolve() for line in read_lines(source_list)]
    if limit is not None:
        source_images = source_images[:limit]

    missing = [path for path in source_images if not path.exists()]
    if missing:
        sample = "\n".join(str(path) for path in missing[:10])
        raise FileNotFoundError(f"{len(missing)} images missing from {source_list}. Sample:\n{sample}")

    out_images: list[str] = []
    fasdd_images: list[Path] = []
    fasdd_label_paths: dict[Path, Path] = {}
    copied = 0

    for src_image in source_images:
        out_image, dst_label = prepare_static_image(src_image, out_dir, split)
        out_images.append(out_image)
        copied += 1
        if is_fasdd_image(src_image):
            fasdd_images.append(src_image)
            fasdd_label_paths[src_image] = dst_label
        if copied % 5000 == 0:
            print(f"{split}: prepared {copied}/{len(source_images)} images", flush=True)

    added_images = 0
    added_boxes = 0
    processed_fasdd = 0
    for batch_images in chunked(fasdd_images, batch):
        results = model.predict(
            source=[path.as_posix() for path in batch_images],
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            classes=[0],
            device=device,
            batch=batch,
            stream=True,
            verbose=False,
        )
        for src_image, result in zip(batch_images, results):
            person_lines = result_to_yolo_person_lines(result, class_id=2)
            append_person_boxes(fasdd_label_paths[src_image], person_lines)
            if person_lines:
                added_images += 1
                added_boxes += len(person_lines)
        processed_fasdd += len(batch_images)
        if processed_fasdd % 5000 < len(batch_images):
            print(
                f"{split}: pseudo-labeled {processed_fasdd}/{len(fasdd_images)} FASDD images, "
                f"images_with_person={added_images}, boxes={added_boxes}",
                flush=True,
            )

    write_lines(out_dir / f"{split}.txt", out_images)
    return copied, added_images, added_boxes


def write_yaml(out_dir: Path) -> Path:
    yaml_path = out_dir / "person_fire_smoke_autoperson.yaml"
    yaml_text = "\n".join(
        [
            f"path: {out_dir.as_posix()}",
            f"train: {(out_dir / 'train.txt').as_posix()}",
            f"val: {(out_dir / 'val.txt').as_posix()}",
            f"test: {(out_dir / 'test.txt').as_posix()}",
            "names:",
            *[f"  {idx}: {name}" for idx, name in CLASS_NAMES.items()],
            "",
        ]
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a fire/smoke/person dataset with pseudo person labels on FASDD images.")
    parser.add_argument("--source-dir", default="datasets/person_fire_smoke", help="Existing combined dataset with train/val/test lists.")
    parser.add_argument("--out-dir", default="datasets/person_fire_smoke_autoperson", help="Output dataset directory.")
    parser.add_argument("--detector", default="yolov8n.pt", help="COCO detector used to pseudo-label person boxes.")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--device", default="0")
    parser.add_argument("--limit", type=int, default=None, help="Optional per-split image limit for smoke tests.")
    args = parser.parse_args()

    from ultralytics import YOLO

    source_dir = Path(args.source_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.detector)
    for split in args.splits:
        copied, added_images, added_boxes = process_split(
            model=model,
            source_list=source_dir / f"{split}.txt",
            out_dir=out_dir,
            split=split,
            imgsz=args.imgsz,
            batch=args.batch,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            limit=args.limit,
        )
        print(f"{split}: images={copied}, fasdd_images_with_person={added_images}, added_person_boxes={added_boxes}", flush=True)

    yaml_path = write_yaml(out_dir)
    print(f"Dataset YAML: {yaml_path}", flush=True)


if __name__ == "__main__":
    main()
