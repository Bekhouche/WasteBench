#!/usr/bin/env python3
"""Phase 8 (efficiency/compression) benchmark harness: latency, peak memory
and GPU power draw per image at batch size 1, for a model on a given device
and precision. Appends one row per (model, device, precision) to
results/s8_efficiency.csv.

Hardware reality, disclosed here and in the paper rather than glossed over:
this environment has NVIDIA L4 GPUs and Xeon CPUs only - no ARM/NPU edge
device, no A100/H100-class datacenter GPU. "cpu" and "cuda" below are
reported as what they are, not mapped onto the paper's original
edge/workstation/datacenter language.

Must be run with the right interpreter per model family (each a separate
process/invocation, since each model family lives in its own environment):
    python3 benchmark_efficiency.py yolo26s   <checkpoint.pt>          (main environment)
    python3 benchmark_efficiency.py fasterrcnn <checkpoint.pt>         (main environment)
    envs/rfdetr/bin/python3 benchmark_efficiency.py rfdetr <checkpoint.pth>
    envs/s4/bin/python3 benchmark_efficiency.py owlv2 google/owlv2-base-patch16-ensemble
"""

import csv
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s8_efficiency.csv"
sys.path.insert(0, str(ROOT))
from wastebench.paths import DATA_DIR  # noqa: E402
SAMPLE_IMAGE = DATA_DIR / "sortwaste" / "raw" / "dataset" / "splited_all_dataset" / "test" / "images"
N_WARMUP = 5
N_TIMED = 50


def append_csv(path: Path, header: list, row: dict):
    exists = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def already_done(model: str, device: str, precision: str) -> bool:
    if not RESULTS_CSV.exists():
        return False
    with open(RESULTS_CSV) as f:
        for row in csv.DictReader(f):
            if row["model"] == model and row["device"] == device and row["precision"] == precision:
                return True
    return False


def get_sample_image() -> Image.Image:
    img_path = next(SAMPLE_IMAGE.glob("*.png"))
    return Image.open(img_path).convert("RGB")


class PowerSampler:
    """Background nvidia-smi polling thread; meaningless on CPU, so only
    used when device is a CUDA index."""

    def __init__(self, gpu_index: int):
        self.gpu_index = gpu_index
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", f"--id={self.gpu_index}",
                     "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2,
                )
                self.samples.append(float(out.stdout.strip()))
            except Exception:
                pass
            time.sleep(0.1)

    def __enter__(self):
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)

    def mean(self):
        return statistics.mean(self.samples) if self.samples else float("nan")


def run_benchmark(model_name: str, predict_fn, device: str):
    img = get_sample_image()

    for _ in range(N_WARMUP):
        predict_fn(img)

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    latencies = []
    sampler = PowerSampler(0) if device == "cuda" else None
    ctx = sampler if sampler is not None else _NullContext()
    with ctx:
        for _ in range(N_TIMED):
            t0 = time.perf_counter()
            predict_fn(img)
            if device == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

    peak_mem_mb = (
        torch.cuda.max_memory_allocated() / 1e6 if device == "cuda"
        else _peak_rss_mb()
    )
    power_w = sampler.mean() if sampler is not None else float("nan")

    return {
        "latency_ms_mean": round(statistics.mean(latencies), 3),
        "latency_ms_median": round(statistics.median(latencies), 3),
        "latency_ms_std": round(statistics.stdev(latencies), 3),
        # on a shared, multi-tenant CPU host, a mean over only 30 runs can be
        # skewed by one transient contention spike from another process;
        # median is reported alongside it for exactly this reason.
        "throughput_fps": round(1000 / statistics.median(latencies), 2),
        "peak_memory_mb": round(peak_mem_mb, 1),
        "power_draw_w": round(power_w, 2) if power_w == power_w else "",
    }


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def _peak_rss_mb() -> float:
    import resource
    # ru_maxrss is KB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1000


def record(model_name: str, device: str, precision: str, metrics: dict):
    row = {"model": model_name, "device": device, "precision": precision, **metrics}
    append_csv(RESULTS_CSV, list(row.keys()), row)
    print(f"[{model_name}/{device}/{precision}] "
          f"latency={metrics['latency_ms_mean']}ms throughput={metrics['throughput_fps']}fps "
          f"peak_mem={metrics['peak_memory_mb']}MB power={metrics['power_draw_w']}W")


# ---------------------------------------------------------------------------
# Per-model-family benchmark functions (each imports only what that family's
# environment actually has installed)
# ---------------------------------------------------------------------------

def bench_yolo26s(weights: str):
    from ultralytics import YOLO

    for device in ["cpu", "cuda"]:
        for precision in (["fp32"] if device == "cpu" else ["fp32", "fp16"]):
            if already_done("yolo26s", device, precision):
                print(f"[yolo26s/{device}/{precision}] already done, skipping")
                continue
            model = YOLO(weights)
            half = precision == "fp16"

            def predict_fn(img, model=model, device=device, half=half):
                model.predict(img, device=device, half=half, verbose=False)

            metrics = run_benchmark("yolo26s", predict_fn, device)
            record("yolo26s", device, precision, metrics)


def bench_fasterrcnn(weights: str):
    import torchvision.transforms.functional as TF
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

    for device in ["cpu", "cuda"]:
        for precision in (["fp32"] if device == "cpu" else ["fp32", "fp16"]):
            if already_done("fasterrcnn-r50fpn", device, precision):
                print(f"[fasterrcnn-r50fpn/{device}/{precision}] already done, skipping")
                continue
            model = fasterrcnn_resnet50_fpn_v2(weights=None, num_classes=2)
            state = torch.load(weights, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval().to(device)
            if precision == "fp16":
                model.half()

            @torch.no_grad()
            def predict_fn(img, model=model, device=device, precision=precision):
                t = TF.to_tensor(img).to(device)
                if precision == "fp16":
                    t = t.half()
                model([t])

            metrics = run_benchmark("fasterrcnn-r50fpn", predict_fn, device)
            record("fasterrcnn-r50fpn", device, precision, metrics)


def bench_rfdetr(weights: str):
    from rfdetr import RFDETRSmall

    # the plain .predict() path warns at runtime that it is "not optimized
    # for inference"; model.inference(dtype=...) switches on RF-DETR's own
    # optimized (compiled) path, which is what a real deployment would use -
    # benchmarking the unoptimized path would not be a fair comparison.
    for device in ["cpu", "cuda"]:
        for precision in (["fp32"] if device == "cpu" else ["fp32", "fp16"]):
            if already_done("rfdetr-small", device, precision):
                print(f"[rfdetr-small/{device}/{precision}] already done, skipping")
                continue
            # device must be passed to the constructor explicitly: RF-DETR
            # does not infer it from torch.cuda.is_available() or anything
            # else in this loop, so a prior version of this function that
            # omitted it silently ran every "cpu" row on GPU too (caught via
            # external review, confirmed by checking torch.cuda.memory_allocated
            # stayed nonzero without this argument; verified at 0 with it).
            model = RFDETRSmall(pretrain_weights=weights, trust_checkpoint=True, device=device)
            dtype = torch.float16 if precision == "fp16" else torch.float32
            model.inference(compile=False, batch_size=1, dtype=dtype)

            def predict_fn(img, model=model):
                model.predict(img, threshold=0.25)

            metrics = run_benchmark("rfdetr-small", predict_fn, device)
            record("rfdetr-small", device, precision, metrics)


def bench_owlv2(model_id: str):
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    for device in ["cpu", "cuda"]:
        for precision in (["fp32"] if device == "cpu" else ["fp32", "fp16"]):
            if already_done("owlv2-base", device, precision):
                print(f"[owlv2-base/{device}/{precision}] already done, skipping")
                continue
            processor = Owlv2Processor.from_pretrained(model_id)
            model = Owlv2ForObjectDetection.from_pretrained(model_id)
            model.eval().to(device)
            if precision == "fp16":
                model.half()
            prompts = [["trash", "litter", "plastic bottle", "cardboard box"]]

            @torch.no_grad()
            def predict_fn(img, model=model, processor=processor, device=device, precision=precision):
                inputs = processor(text=prompts, images=img, return_tensors="pt").to(device)
                if precision == "fp16":
                    inputs["pixel_values"] = inputs["pixel_values"].half()
                outputs = model(**inputs)
                # The other three models' predict_fn each include their own
                # full detection pipeline (NMS/box-decoding/thresholding is
                # inside .predict() for YOLO26-s and RF-DETR, inside
                # torchvision's own eval-mode forward() for Faster R-CNN).
                # A prior version of this function stopped at the raw
                # forward pass, never decoding boxes at all - caught via
                # external review - which measured a cheaper, incomplete
                # pipeline for OWLv2 only and understated its latency
                # relative to the other three.
                target_sizes = torch.tensor([img.size[::-1]])
                processor.post_process_grounded_object_detection(
                    outputs=outputs, target_sizes=target_sizes, threshold=0.1,
                )

            metrics = run_benchmark("owlv2-base", predict_fn, device)
            record("owlv2-base", device, precision, metrics)


DISPATCH = {
    "yolo26s": bench_yolo26s,
    "fasterrcnn": bench_fasterrcnn,
    "rfdetr": bench_rfdetr,
    "owlv2": bench_owlv2,
}


if __name__ == "__main__":
    model_family = sys.argv[1]
    weights_or_id = sys.argv[2]
    DISPATCH[model_family](weights_or_id)
