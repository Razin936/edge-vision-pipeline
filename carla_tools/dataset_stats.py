"""Class statistics for all successfully recorded runs (read from data/raw/batch_log.jsonl)."""

import json
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
LOG_FILE = RAW_DIR / "batch_log.jsonl"
DOCS_FILE = REPO_ROOT / "docs" / "dataset_stats.md"

CLASSES = ["car", "truck", "pedestrian", "cyclist", "traffic_light", "traffic_sign"]
# Must match SPLIT_BY_TOWN in build_dataset.py. Town01 is in train so that both
# traffic-light designs (old-style Town01/02, modern Town03/04/05/10HD) are learned.
SPLITS = {"Town05_Opt": "val", "Town02_Opt": "test"}
IMAGE_H = 600


def ok_runs():
    """Runs marked ok in the batch log (a later entry for the same run wins)."""
    runs = {}
    for line in LOG_FILE.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            if entry["status"] == "ok":
                runs[entry["run"]] = entry
    return list(runs.values())


def table(title, groups, order):
    lines = [f"| {title} | " + " | ".join(CLASSES) + " | total |",
             "|" + "---|" * (len(CLASSES) + 2)]
    for key in order:
        counts = groups[key]
        lines.append(f"| {key} | " + " | ".join(str(counts[c]) for c in CLASSES)
                     + f" | {sum(counts.values())} |")
    return "\n".join(lines)


def percentile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p / 100 * len(values)))] if values else 0


def towns_in(split):
    """Town names of one split, for the report text (generated from SPLITS, so it never gets out of date)."""
    return ", ".join(town.replace("_Opt", "") for town, s in SPLITS.items() if s == split)


def main():
    by_split, by_town, by_weather = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    images, empty = Counter(), Counter()
    tl_heights = []

    runs = ok_runs()
    for entry in runs:
        split = SPLITS.get(entry["town"], "train")
        for label_file in sorted((RAW_DIR / entry["run"] / "labels").glob("*.txt")):
            boxes = [line.split() for line in label_file.read_text().splitlines() if line.strip()]
            images[split] += 1
            if not boxes:
                empty[split] += 1
            for parts in boxes:
                name = CLASSES[int(parts[0])]
                by_split[split][name] += 1
                by_town[entry["town"]][name] += 1
                by_weather[entry["weather"]][name] += 1
                if name == "traffic_light":
                    tl_heights.append(float(parts[4]) * IMAGE_H)

    splits = ["train", "val", "test"]
    report = [
        "# Dataset statistics",
        "",
        f"{len(runs)} runs, {sum(images.values())} images (raw recordings, before removing extra "
        f"background images). Split by town: val = {towns_in('val')}, test = {towns_in('test')}, "
        "train = all other towns.",
        "",
        "| split | images | images without boxes |",
        "|---|---|---|",
        *[f"| {s} | {images[s]} | {empty[s]} |" for s in splits],
        "",
        table("split", by_split, splits),
        "",
        table("town", by_town, sorted(by_town)),
        "",
        table("weather", by_weather, sorted(by_weather)),
        "",
        f"Traffic light box height (px): 10th percentile {percentile(tl_heights, 10):.0f}, "
        f"median {percentile(tl_heights, 50):.0f}, 90th percentile {percentile(tl_heights, 90):.0f}; "
        f"{sum(h < 10 for h in tl_heights)} of {len(tl_heights)} boxes are under 10 px tall.",
    ]
    text = "\n".join(report) + "\n"
    print(text)
    DOCS_FILE.write_text(text)
    print(f"Saved to {DOCS_FILE}")


if __name__ == "__main__":
    main()