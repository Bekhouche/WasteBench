"""Unified sample format every per-dataset loader converts into.

A loader's job is: read the dataset's native annotation format, apply the
dataset's mapping table (wastebench.taxonomy.load_mapping), and yield
UnifiedAnnotation records. Nothing downstream (training, eval) should ever
touch a native label or native file layout directly.
"""

from dataclasses import dataclass, field


@dataclass
class UnifiedBox:
    x: float
    y: float
    w: float
    h: float
    native_label: str
    level0: str
    level1: str


@dataclass
class UnifiedImage:
    dataset: str
    split: str
    image_path: str
    width: int
    height: int
    boxes: list[UnifiedBox] = field(default_factory=list)
    source_video_or_sequence: str | None = None  # for dedup / leakage checks
