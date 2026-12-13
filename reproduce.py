"""Verify the paper archive, then rebuild figures and table rows without a GPU."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product, accumulate
from math import prod
from pathlib import Path
from statistics import median

from reproduction.matrix.design import FORMATS, GROUPS, MODELS, TASKS, records
from reproduction.matrix.work import assignment

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
LEVELS = ("1", "2", "4")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    path = DATA / name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def check_quality(rows):
    expected = {}
    for model, task in product(MODELS, TASKS):
        _, total, panel = TASKS[task]
        for fmt in FORMATS:
            expected[model, task, "clean", fmt, ""] = total
            expected[model, task, "W3", fmt, ""] = panel * 20
        expected[model, task, "W1", "BF16", ""] = panel * 20
    for model, group in product(("q8", "l8"), GROUPS):
        expected[model, "ai2_arc", "W2", "BF16", group] = 1024
    counts = Counter()
    for row in rows:
        key = tuple(row[k] for k in ("model", "task", "study", "format", "group"))
        require(expected.pop(key, None) == int(row["n"]), f"Invalid or duplicate cell {key}")
        counts[row["study"]] += int(row["n"])
        if row["study"] != "clean":
            require(float(row["lo"]) <= float(row["loss"]) <= float(row["hi"]), f"CI mismatch {key}")
    require(not expected, f"Missing cells {list(expected)}")
    print(f"Verified {len(rows)} quality cells and {sum(counts[s] for s in ('W1','W2','W3')):,} injections.")


def summarize(timings):
    panels = list(product(MODELS, TASKS, ["bench"])) + [(m, "ai2_arc", "long") for m in ("q8", "l8")]
    groups = defaultdict(list)
    jobs = set()
    for r in timings:
        key = tuple(r[k] for k in ("model", "task", "study", "gpus", "replicas"))
        require(r["job"] not in jobs and float(r["max_score_error"]) == 0, f"Check job {r['job']}")
        require((r["chunks"], r["schedule"], r["storage"]) == ("1", "static", "dpc"), str(key))
        require(int(r["requests"]) == (2048 if r["study"] == "long" else 512), str(key))
        jobs.add(r["job"])
        groups[key].append(r)
    require(set(groups) == {(*p, g, r) for p, g, r in product(panels, LEVELS, LEVELS)},
            "Incomplete or unexpected timing grid")
    grid = []
    for (m, t, s, g, r), group in sorted(groups.items()):
        require(sorted(int(x["round"]) for x in group) == list(range(5)), f"Rounds {m}/{t}/{s}/{g}/{r}")
        grid.append(dict(model=m, task=t, study=s, gpus=g, replicas_per_gpu=r,
                         median_wall_s=median(float(x["wall_s"]) for x in group),
                         median_eval_s=median(float(x["eval_max_s"]) for x in group)))
    for name in ("worker_intervals", "device_samples"):
        require({r["job"] for r in read(f"traces/{name}.csv.gz")} == jobs, f"Trace coverage {name}")
    print(f"Verified {len(jobs)} launches, {len(grid)} five-round medians and both trace files.")
    return grid


def check_arc():
    meta = json.loads((DATA / "metadata/assets.json").read_text())
    for split, sha in meta["datasets"]["ai2_arc"]["hashes"].items():
        file = ROOT / f"reproduction/assets/datasets/ai2_arc/{split}.jsonl"
        require(hashlib.sha256(file.read_bytes()).hexdigest() == sha, f"ARC {split} digest")
    # Logical Qwen3-8B projection dimensions from the frozen model configuration.
    shapes = {"self_attn.q_proj": (4096, 4096), "self_attn.o_proj": (4096, 4096),
              "self_attn.k_proj": (1024, 4096), "self_attn.v_proj": (1024, 4096),
              "mlp.gate_proj": (12288, 4096), "mlp.up_proj": (12288, 4096),
              "mlp.down_proj": (4096, 12288)}
    pool = {f"model.layers.{i}.{name}.weight": shape for i in range(36) for name, shape in shapes.items()}
    names = sorted(pool)
    pools = {"W3": (names, list(accumulate(prod(pool[k]) for k in names)), pool)}
    expected = {(i, r) for i, _ in records("ai2_arc", "long") for r in range(8)}
    fields = ("prediction", "tokens_hash", "correct", "format_failure", "truncated", "status", "mutation")
    outputs = []
    for layout in ("serial", "parallel"):
        trials = {}
        with gzip.open(DATA / f"traces/qwen8_arc_{layout}_outputs.jsonl.gz", "rt") as stream:
            for line in stream:
                row = json.loads(line)
                key = tuple(row["id"])
                require(key not in trials and key in expected, f"Unexpected {layout} trial {key}")
                f = row["mutation"]
                require(f["draw"] == assignment(pools, "q8", "ai2_arc", "long", "", *key)
                        and f["applied"] and f["persisted"] and f["restored"]
                        and f["bit"] == f["draw"]["bits"]["16"]
                        and f["before"] ^ f["after"] == 1 << f["bit"], f"Injection mismatch {key}")
                trials[key] = tuple(row[field] for field in fields)
        require(trials.keys() == expected, f"Incomplete {layout} output")
        outputs.append(trials)
    require(outputs[0] == outputs[1], "Serial and parallel predictions differ")
    print("Verified ARC splits and 2,048 paired draws, mutations and outputs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Use only Python's standard library")
    args = parser.parse_args()
    quality = read("reliability/reliability.csv")
    timings = read("performance/timings.csv")
    check_quality(quality)
    grid = summarize(timings)
    check_arc()
    q8 = {(r["gpus"], r["replicas_per_gpu"]): r for r in grid
          if r["model"] == "q8" and r["study"] == "long"}
    for metric in ("median_wall_s", "median_eval_s"):
        start, end = q8["1", "1"][metric], q8["4", "4"][metric]
        print(f"{metric}  {start:.2f} s / {end:.2f} s = {start/end:.2f}x")
    if not args.verify_only:
        from analysis import figures, tables
        figures.build(quality, grid, timings)
        tables.build(quality, grid)
        print("Wrote six figures and rows for Tables I–IV under generated/.")


if __name__ == "__main__":
    main()
