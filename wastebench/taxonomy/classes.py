"""Unified WasteBench label taxonomy.

Two levels so every source dataset can participate even when its native
label set is coarser (single-class) or finer (many SKUs) than ours.
"""

LEVEL0 = ["background", "waste", "ignore"]  # "ignore": not a waste object at
# all (e.g. StreetView-Waste's container/bin classes) - excluded from both
# detection targets and evaluation, distinct from "background" (a true
# negative region a detector should learn to reject).

LEVEL1 = [
    "plastic",
    "paper_cardboard",
    "metal",
    "glass",
    "other",
    "ignore",
]
