"""Record a batch of CARLA runs: every town x weather combination, then label each run.

Default (no options): the YOLO dataset in data/raw, 6 towns x 5 weathers x 80 samples, seeds 1000+.
Traffic-light batch (own folder, so data/raw stays untouched):
    python carla_tools/batch_record.py --out data/raw_tl --seed-base 2000
        --towns Town01_Opt Town02_Opt Town03_Opt Town05_Opt Town10HD_Opt
Rare-class batch (all lights frozen yellow):
    python carla_tools/batch_record.py --out data/raw_tl_yellow --seed-base 3000 --samples 40
        --force-tl-state Yellow --towns Town01_Opt Town02_Opt Town03_Opt Town05_Opt Town10HD_Opt
Continuous sequences for tracking (10 Hz, 20 s each):
    python carla_tools/batch_record.py --out data/raw_seq --seed-base 4000 --samples 200 --every-ticks 2
        --no-previews --towns Town02_Opt Town03_Opt Town05_Opt Town10HD_Opt --weathers clear_noon rain_night

Resumable: finished runs are written to <out>/batch_log.jsonl and skipped on restart.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
REPO_ROOT = TOOLS.parent

TOWNS = ["Town01_Opt", "Town02_Opt", "Town03_Opt", "Town04_Opt", "Town05_Opt", "Town10HD_Opt"]
WEATHERS = ["clear_noon", "rain_noon", "fog", "clear_sunset", "rain_night"]
MAX_FAILURES_IN_ROW = 3   # stop if CARLA seems to have crashed


def parse_args():
    parser = argparse.ArgumentParser(description="Record and label a batch of CARLA runs.")
    parser.add_argument("--out", default="data/raw", help="output folder, relative to the repo (default: data/raw)")
    parser.add_argument("--towns", nargs="+", default=TOWNS, help="maps to record (default: all six)")
    parser.add_argument("--weathers", nargs="+", default=WEATHERS, help="weather presets (default: all five)")
    parser.add_argument("--samples", type=int, default=80, help="frames per run (default: 80)")
    parser.add_argument("--seed-base", type=int, default=1000, help="run number i gets seed seed_base + i")
    parser.add_argument("--force-tl-state", default=None, choices=["Red", "Yellow", "Green"],
                        help="passed to the recorder: freeze all traffic lights in this state")
    parser.add_argument("--every-ticks", type=int, default=0,
                        help="passed to the recorder: save every N ticks (continuous sequence)")
    parser.add_argument("--no-previews", action="store_true", help="passed to the recorder: no preview images")
    return parser.parse_args()


def load_done(log_file):
    """(town, weather) pairs that already finished successfully."""
    done = set()
    if log_file.exists():
        for line in log_file.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                if entry["status"] == "ok":
                    done.add((entry["town"], entry["weather"]))
    return done


def newest_run(raw_dir):
    runs = sorted(p for p in raw_dir.glob("run_*") if p.is_dir())
    return runs[-1] if runs else None


def main():
    args = parse_args()
    raw_dir = REPO_ROOT / args.out
    log_file = raw_dir / "batch_log.jsonl"
    raw_dir.mkdir(parents=True, exist_ok=True)

    plan = [(town, weather) for town in args.towns for weather in args.weathers]   # grouped by town: each map loads once
    done = load_done(log_file)
    todo = sum(1 for p in plan if p not in done)
    print(f"Output: {raw_dir}")
    print(f"Plan: {len(plan)} runs, {len(plan) - todo} already done, {todo} to record.")

    failures = 0
    for index, (town, weather) in enumerate(plan):
        if (town, weather) in done:
            continue
        seed = args.seed_base + index   # different seed per run: different start point and traffic
        print(f"\n=== {town} | {weather} | seed {seed} ===", flush=True)
        start = time.time()
        before = newest_run(raw_dir)

        command = [sys.executable, str(TOOLS / "record_dataset.py"),
                   "--town", town, "--weather", weather,
                   "--samples", str(args.samples), "--seed", str(seed), "--out", args.out]
        if args.force_tl_state:
            command += ["--force-tl-state", args.force_tl_state]
        if args.every_ticks:
            command += ["--every-ticks", str(args.every_ticks)]
        if args.no_previews:
            command += ["--no-previews"]
        record = subprocess.run(command)
        newest = newest_run(raw_dir)
        run_dir = newest if newest is not None and newest != before else None

        # meta.json is written only at the very end of a complete recording, so it is the success signal.
        # (The CARLA client can exit with a non-zero code on Windows even after finishing cleanly.)
        recorded = run_dir is not None and (run_dir / "meta.json").exists()
        if record.returncode != 0:
            print(f"Note: recorder exit code {record.returncode}, "
                  f"meta.json {'present' if recorded else 'missing'}.", flush=True)

        labelled = False
        if recorded:
            label = subprocess.run([sys.executable, str(TOOLS / "make_labels.py"), str(run_dir)])
            labelled = label.returncode == 0
        ok = recorded and labelled

        entry = {"town": town, "weather": weather, "seed": seed,
                 "run": run_dir.name if run_dir else None,
                 "status": "ok" if ok else "failed",
                 "record_exit_code": record.returncode,
                 "minutes": round((time.time() - start) / 60, 1)}
        with log_file.open("a") as log:
            log.write(json.dumps(entry) + "\n")
        print(f"--> {entry['status']} in {entry['minutes']} min", flush=True)

        failures = 0 if ok else failures + 1
        if failures >= MAX_FAILURES_IN_ROW:
            print("\nThree runs failed in a row: CARLA has probably crashed.")
            print("Restart CARLA and run this script again. Finished runs are skipped.")
            sys.exit(1)

    print("\nBatch finished. Log:", log_file)


if __name__ == "__main__":
    main()