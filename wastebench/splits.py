"""Fixed-seed train/val/test split assignment for datasets with no official
split (TACO, UAVVaste, IWHR_AI_Lable_Floater_V1).

Items are assigned by GROUP, not individually, so that near-duplicate frames
from the same source video/sequence/batch never end up split across train
and test. A dataset with no such grouping signal just gets one singleton
group per item, which reduces to a plain seeded random split.
"""

import random

SEED = 42
RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def assign_splits(
    groups: dict[str, list[str]],
    ratios: dict[str, float] = RATIOS,
    seed: int = SEED,
) -> dict[str, str]:
    """groups: {group_key: [item_id, ...]}. Returns {item_id: split_name}.

    Greedy balancing: shuffle group order deterministically, then assign each
    whole group to whichever split is currently furthest below its target
    share of the total item count.
    """
    assert abs(sum(ratios.values()) - 1.0) < 1e-6, "ratios must sum to 1"

    total_items = sum(len(ids) for ids in groups.values())
    targets = {split: ratio * total_items for split, ratio in ratios.items()}
    assigned_counts = {split: 0 for split in ratios}

    group_keys = list(groups.keys())
    random.Random(seed).shuffle(group_keys)

    item_to_split = {}
    for key in group_keys:
        # split currently furthest below its target count gets this group
        split = max(ratios, key=lambda s: targets[s] - assigned_counts[s])
        for item_id in groups[key]:
            item_to_split[item_id] = split
        assigned_counts[split] += len(groups[key])

    return item_to_split
