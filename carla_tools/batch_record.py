"""Record the full dataset: every town x weather combination, then label each run.

Resumable: finished runs are written to data/raw/batch_log.jsonl and skipped on restart.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
RAW_DIR = TOOLS.parent / "data" / "raw"
LOG_FILE = RAW_DIR / "batch_log.jsonl"

TOWNS = ["Town01_Opt", "Town02_Opt", "Town03_Opt", "Town04_Opt", "Town05_Opt", "Town10HD_Opt"]
WEATHERS = ["clear_noon", "rain_noon", "fog", "clear_sunset", "rain_night"]
SAMPLES_PER_RUN = 80
MAX_FAILURES_IN_ROW = 3   # stop if CARLA seems to have crashed


def load_done():
    """(town, weather) pairs that already finished successfully."""
    done = set()
    if LOG_FILE.exists():
        for line in LOG_FILE.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                if entry["status"] == "ok":
                    done.add((entry["town"], entry["weather"]))
    return done


def newest_run():
    runs = sorted(p for p in RAW_DIR.glob("run_*") if p.is_dir())
    return runs[-1] if runs else None


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    plan = [(town, weather) for town in TOWNS for weather in WEATHERS]   # grouped by town: each map loads once
    done = load_done()
    print(f"Plan: {len(plan)} runs, {len(done)} already done, {len(plan) - len(done)} to record.")

    failures = 0
    for index, (town, weather) in enumerate(plan):
        if (town, weather) in done:
            continue
        seed = 1000 + index   # different seed per run: different start point and traffic
        print(f"\n=== {town} | {weather} | seed {seed} ===", flush=True)
        start = time.time()
        before = newest_run()

        record = subprocess.run([sys.executable, str(TOOLS / "record_dataset.py"),
                                 "--town", town, "--weather", weather,
                                 "--samples", str(SAMPLES_PER_RUN), "--seed", str(seed)])
        newest = newest_run()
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
        with LOG_FILE.open("a") as log:
            log.write(json.dumps(entry) + "\n")
        print(f"--> {entry['status']} in {entry['minutes']} min", flush=True)

        failures = 0 if ok else failures + 1
        if failures >= MAX_FAILURES_IN_ROW:
            print("\nThree runs failed in a row: CARLA has probably crashed.")
            print("Restart CARLA and run this script again. Finished runs are skipped.")
            sys.exit(1)

    print("\nBatch finished. Log:", LOG_FILE)


if __name__ == "__main__":
    main()