"""Shared loader for datasets whose native annotations are already COCO JSON
(SortWaste, ZeroWaste-f, TACO, UAVVaste all qualify)."""

import json
from pathlib import Path

from wastebench.taxonomy import load_mapping
from .base import UnifiedBox, UnifiedImage


def load_coco_split(
    dataset: str,
    json_path: Path,
    images_root: Path,
    split: str,
) -> list[UnifiedImage]:
    """Parse one COCO-format annotation file into UnifiedImage records.

    `dataset` selects the mapping table (data/mappings/<dataset>.csv).
    Native category names in the JSON must match that table's native_label
    column exactly - a KeyError here means the mapping table is stale.
    """
    with open(json_path) as f:
        coco = json.load(f)

    mapping = load_mapping(dataset)
    cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}

    boxes_by_image: dict[int, list[UnifiedBox]] = {}
    for ann in coco["annotations"]:
        native_label = cat_id_to_name[ann["category_id"]]
        row = mapping[native_label]
        x, y, w, h = ann["bbox"]
        box = UnifiedBox(
            x=x, y=y, w=w, h=h,
            native_label=native_label,
            level0=row["level0"],
            level1=row["level1"],
        )
        boxes_by_image.setdefault(ann["image_id"], []).append(box)

    images = []
    for img in coco["images"]:
        images.append(UnifiedImage(
            dataset=dataset,
            split=split,
            image_path=str(images_root / img["file_name"]),
            width=img["width"],
            height=img["height"],
            boxes=boxes_by_image.get(img["id"], []),
        ))

    return images
