from __future__ import annotations

import argparse
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def label_path_for_image(image_path: Path, dataset_root: Path) -> Path:
    dataset_root_text = dataset_root.as_posix().rstrip("/")
    image_text = image_path.as_posix()
    if not image_text.startswith(dataset_root_text + "/"):
        raise ValueError(f"Image is not under dataset root: {image_path}")
    rel = Path(image_text[len(dataset_root_text) + 1 :])
    parts = list(rel.parts)
    if not parts or parts[0] != "images":
        raise ValueError(f"Image is not under dataset images directory: {image_path}")
    parts[0] = "labels"
    label_rel = Path(*parts).with_suffix(".txt")
    return dataset_root / label_rel


def has_class(label_path: Path, class_id: int) -> bool:
    if not label_path.exists():
        return False
    prefix = f"{class_id} "
    with label_path.open("r", encoding="utf-8") as f:
        return any(line.startswith(prefix) for line in f)


def collect_labels_with_class(labels_roots: list[Path], class_id: int) -> set[str]:
    prefix = f"{class_id} "
    matches: set[str] = set()
    for labels_root in labels_roots:
        if not labels_root.exists():
            continue
        for label_path in labels_root.glob("*.txt"):
            try:
                with label_path.open("r", encoding="utf-8") as f:
                    if any(line.startswith(prefix) for line in f):
                        matches.add(label_path.as_posix())
            except OSError:
                continue
    return matches


def label_subdirs_for_train(image_lines: list[str], dataset_root: Path) -> list[Path]:
    subdirs: set[str] = set()
    for line in image_lines:
        image_path = Path(line)
        image_text = image_path.as_posix()
        root_text = dataset_root.as_posix().rstrip("/")
        if not image_text.startswith(root_text + "/"):
            continue
        rel = Path(image_text[len(root_text) + 1 :])
        parts = list(rel.parts)
        if len(parts) >= 2 and parts[0] == "images":
            subdirs.add(parts[1])
    return [dataset_root / "labels" / subdir for subdir in sorted(subdirs)]


def write_yaml(path: Path, dataset_root: Path, train: Path, val: Path, test: Path) -> None:
    text = "\n".join(
        [
            f"path: {dataset_root.as_posix()}",
            f"train: {train.as_posix()}",
            f"val: {val.as_posix()}",
            f"test: {test.as_posix()}",
            "names:",
            "  0: fire",
            "  1: smoke",
            "  2: person",
            "",
        ]
    )
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a YOLO dataset YAML with fire images oversampled in train.txt.")
    parser.add_argument("--source-yaml", default="datasets/person_fire_smoke_autoperson/person_fire_smoke_autoperson.yaml")
    parser.add_argument("--dataset-root", default="datasets/person_fire_smoke_autoperson")
    parser.add_argument("--train-list", default="datasets/person_fire_smoke_autoperson/train.txt")
    parser.add_argument("--val-list", default="datasets/person_fire_smoke_autoperson/val.txt")
    parser.add_argument("--test-list", default="datasets/person_fire_smoke_autoperson/test.txt")
    parser.add_argument("--out-train-list", default="datasets/person_fire_smoke_autoperson/train_firex2.txt")
    parser.add_argument("--out-yaml", default="datasets/person_fire_smoke_autoperson/person_fire_smoke_autoperson_firex2.yaml")
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--extra-copies", type=int, default=1, help="Number of extra copies for each matching image.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    train_list = Path(args.train_list)
    out_train_list = Path(args.out_train_list)
    out_yaml = Path(args.out_yaml)
    val_list = Path(args.val_list).resolve()
    test_list = Path(args.test_list).resolve()

    image_lines = [line.strip() for line in train_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    label_roots = label_subdirs_for_train(image_lines, dataset_root)
    if args.class_id in {0, 1}:
        fasdd_train = dataset_root / "labels" / "fasdd_train"
        if fasdd_train.exists():
            label_roots = [fasdd_train]
    labels_with_class = collect_labels_with_class(label_roots, args.class_id)
    fire_lines: list[str] = []
    missing_labels = 0

    for line in image_lines:
        image_path = Path(line)
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label_path = label_path_for_image(image_path, dataset_root)
        if not label_path.exists():
            missing_labels += 1
            continue
        if label_path.as_posix() in labels_with_class:
            fire_lines.append(line)

    oversampled = image_lines + fire_lines * args.extra_copies
    out_train_list.write_text("\n".join(oversampled) + "\n", encoding="utf-8")
    write_yaml(out_yaml, dataset_root, out_train_list.resolve(), val_list, test_list)

    print(f"source_train_images={len(image_lines)}")
    print(f"scanned_label_dirs={','.join(path.as_posix() for path in label_roots)}")
    print(f"class_{args.class_id}_images={len(fire_lines)}")
    print(f"extra_copies={args.extra_copies}")
    print(f"oversampled_train_images={len(oversampled)}")
    print(f"missing_labels={missing_labels}")
    print(f"out_train_list={out_train_list.resolve()}")
    print(f"out_yaml={out_yaml.resolve()}")


if __name__ == "__main__":
    main()
