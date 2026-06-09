from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


COCO_ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMAGE_URL_TEMPLATE = "http://images.cocodataset.org/{split}/{file_name}"


def download_file(url: str, dst: Path, retries: int = 3, timeout: int = 30) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return

    tmp = dst.with_suffix(dst.suffix + ".tmp")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response, tmp.open("wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.replace(dst)
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if tmp.exists():
                tmp.unlink()
            if attempt == retries:
                raise RuntimeError(f"Failed to download {url}: {exc}") from exc
            time.sleep(1.5 * attempt)


def xywh_to_yolo(box: list[float], image_width: int, image_height: int) -> tuple[float, float, float, float] | None:
    x, y, w, h = box
    if w <= 0 or h <= 0 or image_width <= 0 or image_height <= 0:
        return None

    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(float(image_width), x + w)
    y2 = min(float(image_height), y + h)
    w = x2 - x1
    h = y2 - y1
    if w <= 1 or h <= 1:
        return None

    cx = (x1 + x2) / 2.0 / image_width
    cy = (y1 + y2) / 2.0 / image_height
    nw = w / image_width
    nh = h / image_height
    return cx, cy, nw, nh


def extract_annotation_file(zip_path: Path, split: str, annotation_dir: Path) -> Path:
    annotation_path = annotation_dir / f"instances_{split}.json"
    if annotation_path.exists():
        return annotation_path

    wanted = f"annotations/instances_{split}.json"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        if wanted not in zf.namelist():
            raise FileNotFoundError(f"{wanted} not found in {zip_path}")
        with zf.open(wanted) as src, annotation_path.open("wb") as dst:
            dst.write(src.read())
    return annotation_path


def build_person_index(annotation_path: Path, split: str, include_crowd: bool) -> tuple[dict[int, dict], dict[int, list[dict]]]:
    print(f"Loading annotations: {annotation_path}")
    with annotation_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    person_categories = [cat for cat in data["categories"] if cat["name"] == "person"]
    if not person_categories:
        raise RuntimeError("COCO category 'person' not found")
    person_category_id = person_categories[0]["id"]

    images_by_id = {image["id"]: image for image in data["images"]}
    person_annotations: dict[int, list[dict]] = {}

    for ann in data["annotations"]:
        if ann["category_id"] != person_category_id:
            continue
        if ann.get("iscrowd", 0) and not include_crowd:
            continue
        image_id = ann["image_id"]
        if image_id in images_by_id:
            person_annotations.setdefault(image_id, []).append(ann)

    print(f"Found {len(person_annotations)} {split} images with person annotations")
    return images_by_id, person_annotations


def write_label_file(
    label_path: Path,
    image_info: dict,
    annotations: list[dict],
    class_id: int,
) -> int:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    width = int(image_info["width"])
    height = int(image_info["height"])

    rows = []
    for ann in annotations:
        converted = xywh_to_yolo(ann["bbox"], width, height)
        if converted is None:
            continue
        cx, cy, w, h = converted
        rows.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    if not rows:
        return 0

    label_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)


def download_image_task(
    image_url_template: str,
    split: str,
    image_info: dict,
    image_dir: Path,
    overwrite: bool,
) -> Path:
    file_name = image_info["file_name"]
    dst = image_dir / file_name
    if dst.exists() and dst.stat().st_size > 0 and not overwrite:
        return dst
    if overwrite and dst.exists():
        dst.unlink()
    url = image_url_template.format(split=split, file_name=file_name)
    download_file(url, dst)
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download COCO person images and convert person boxes to YOLO labels."
    )
    parser.add_argument("--output", default="datasets/coco_person", help="Output dataset directory.")
    parser.add_argument("--split", default="train2017", choices=["train2017", "val2017"])
    parser.add_argument("--max-images", type=int, default=0, help="Limit image count. 0 means all person images.")
    parser.add_argument("--seed", type=int, default=0, help="Shuffle seed used with --max-images.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel image download workers.")
    parser.add_argument("--class-id", type=int, default=0, help="YOLO class id to write for person.")
    parser.add_argument("--include-crowd", action="store_true", help="Keep COCO iscrowd person annotations.")
    parser.add_argument("--overwrite", action="store_true", help="Redownload existing images.")
    parser.add_argument("--annotations-url", default=COCO_ANNOTATIONS_URL)
    parser.add_argument("--image-url-template", default=COCO_IMAGE_URL_TEMPLATE)
    args = parser.parse_args()

    output_dir = Path(args.output).resolve()
    download_dir = output_dir / "downloads"
    annotation_dir = output_dir / "annotations"
    image_dir = output_dir / "images" / args.split
    label_dir = output_dir / "labels" / args.split

    zip_path = download_dir / "annotations_trainval2017.zip"
    if zip_path.exists() and not zipfile.is_zipfile(zip_path):
        print(f"Removing invalid annotation zip: {zip_path}")
        zip_path.unlink()
    print(f"Downloading annotations if needed: {args.annotations_url}")
    download_file(args.annotations_url, zip_path)
    if not zipfile.is_zipfile(zip_path):
        zip_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded annotation file is not a valid zip: {zip_path}")
    annotation_path = extract_annotation_file(zip_path, args.split, annotation_dir)

    images_by_id, person_annotations = build_person_index(annotation_path, args.split, args.include_crowd)
    image_ids = sorted(person_annotations)
    if args.max_images > 0 and args.max_images < len(image_ids):
        rng = random.Random(args.seed)
        rng.shuffle(image_ids)
        image_ids = sorted(image_ids[: args.max_images])

    print(f"Preparing {len(image_ids)} images in {output_dir}")
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    downloaded_paths: dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        future_to_id = {
            executor.submit(
                download_image_task,
                args.image_url_template,
                args.split,
                images_by_id[image_id],
                image_dir,
                args.overwrite,
            ): image_id
            for image_id in image_ids
        }
        for index, future in enumerate(as_completed(future_to_id), start=1):
            image_id = future_to_id[future]
            try:
                downloaded_paths[image_id] = future.result()
            except Exception as exc:
                failures.append(f"{images_by_id[image_id]['file_name']}: {exc}")
            if index % 200 == 0 or index == len(future_to_id):
                print(f"Downloaded/checked {index}/{len(future_to_id)} images")

    list_path = output_dir / f"{args.split}_person.txt"
    total_boxes = 0
    image_paths = []
    for image_id in image_ids:
        image_path = downloaded_paths.get(image_id)
        if image_path is None:
            continue
        label_path = label_dir / (Path(images_by_id[image_id]["file_name"]).stem + ".txt")
        num_boxes = write_label_file(label_path, images_by_id[image_id], person_annotations[image_id], args.class_id)
        if num_boxes <= 0:
            continue
        total_boxes += num_boxes
        image_paths.append(image_path.resolve())

    list_path.write_text("\n".join(str(path).replace("\\", "/") for path in image_paths) + "\n", encoding="utf-8")

    yaml_path = output_dir / "coco_person.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {output_dir.as_posix()}",
                f"train: {list_path.as_posix()}",
                "names:",
                "  0: person",
                "",
            ]
        ),
        encoding="utf-8",
    )

    if failures:
        failed_path = output_dir / f"{args.split}_download_failures.txt"
        failed_path.write_text("\n".join(failures) + "\n", encoding="utf-8")
        print(f"WARNING: {len(failures)} image downloads failed. See {failed_path}", file=sys.stderr)

    print(f"Done. Images: {len(image_paths)}, person boxes: {total_boxes}")
    print(f"Image list: {list_path}")
    print(f"Dataset YAML: {yaml_path}")


if __name__ == "__main__":
    main()
