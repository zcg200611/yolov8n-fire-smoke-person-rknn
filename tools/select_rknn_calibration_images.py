from __future__ import annotations

import argparse
import shutil
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def label_for_image(image_path: Path) -> Path:
    text = image_path.as_posix()
    if "/images/" not in text:
        raise ValueError(f"Image path does not contain /images/: {image_path}")
    return Path(text.replace("/images/", "/labels/")).with_suffix(".txt")


def label_class_counts(label_path: Path) -> dict[int, int]:
    counts = {0: 0, 1: 0, 2: 0}
    if not label_path.exists():
        return counts

    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            try:
                class_id = int(float(parts[0]))
            except ValueError:
                continue
            if class_id in counts:
                counts[class_id] += 1
    return counts


def read_split(split_file: Path) -> list[Path]:
    return [
        Path(line.strip()).resolve()
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def copy_selected(
    selected: list[tuple[Path, dict[int, int], str]],
    output_dir: Path,
    list_path: Path,
    manifest_path: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    list_path.parent.mkdir(parents=True, exist_ok=True)

    list_lines: list[str] = []
    manifest_lines = ["# class ids: 0=fire, 1=smoke, 2=person"]

    for index, (image_path, counts, sample_type) in enumerate(selected, 1):
        prefix = "negative_" if sample_type == "negative" else ""
        target = output_dir / f"{index:03d}_{prefix}{image_path.name}"
        shutil.copy2(image_path, target)
        list_lines.append(target.as_posix())
        manifest_lines.append(
            "\t".join(
                [
                    target.as_posix(),
                    f"fire={counts[0]}",
                    f"smoke={counts[1]}",
                    f"person={counts[2]}",
                    f"source={image_path.as_posix()}",
                    f"type={sample_type}",
                ]
            )
        )

    list_path.write_text("\n".join(list_lines) + "\n", encoding="utf-8")
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select RKNN INT8 calibration images from a YOLO split with class-aware coverage."
    )
    parser.add_argument("--split-file", default="datasets/person_fire_smoke_autoperson/train.txt")
    parser.add_argument("--output-dir", default="datasets/rknn_calibration/person_fire_smoke_mix70")
    parser.add_argument("--output-list", default="configs/rknn_calibration.txt")
    parser.add_argument("--all-class-count", type=int, default=60)
    parser.add_argument("--negative-count", type=int, default=10)
    args = parser.parse_args()

    split_file = Path(args.split_file).resolve()
    output_dir = Path(args.output_dir).resolve()
    list_path = Path(args.output_list).resolve()
    manifest_path = output_dir / "manifest.txt"

    all_class: list[tuple[Path, dict[int, int], str]] = []
    negative: list[tuple[Path, dict[int, int], str]] = []

    seen: set[Path] = set()
    for image_path in read_split(split_file):
        if image_path in seen or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        seen.add(image_path)
        if not image_path.exists():
            continue

        counts = label_class_counts(label_for_image(image_path))
        has_fire_smoke_person = all(counts[class_id] > 0 for class_id in (0, 1, 2))
        is_negative = all(counts[class_id] == 0 for class_id in (0, 1, 2))

        if has_fire_smoke_person and len(all_class) < args.all_class_count:
            all_class.append((image_path, counts, "all_classes"))
        elif is_negative and len(negative) < args.negative_count:
            negative.append((image_path, counts, "negative"))

        if len(all_class) >= args.all_class_count and len(negative) >= args.negative_count:
            break

    if len(all_class) < args.all_class_count:
        raise RuntimeError(f"Only found {len(all_class)} all-class images")
    if len(negative) < args.negative_count:
        raise RuntimeError(f"Only found {len(negative)} negative images")

    selected = all_class + negative
    copy_selected(selected, output_dir, list_path, manifest_path)

    print(f"all_class={len(all_class)}")
    print(f"negative={len(negative)}")
    print(f"total={len(selected)}")
    print(f"output_dir={output_dir}")
    print(f"output_list={list_path}")
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
