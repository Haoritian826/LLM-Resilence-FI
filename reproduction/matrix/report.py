"""Verify paired outputs and produce auditable reliability and scaling tables."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from .design import (
    CHAT_TEMPLATE_POLICY,
    FORMATS,
    GROUPS,
    LLAMA_MODELS,
    MODELS,
    ROOT,
    TASKS,
    records,
    repeats,
    save,
)


ACTIVE_TASKS = tuple(TASKS)


def samples(directory):
    for file in sorted(directory.glob("worker-*.jsonl")):
        with file.open() as f:
            for line in f:
                yield json.loads(line)


def results():
    for file in (ROOT / "runs").glob("*/complete.json"):
        yield file.parent, json.loads(file.read_text())


def equivalent(ref, path):
    left = {}
    for row in samples(ref):
        key = tuple(row["id"])
        if key in left:
            raise ValueError(f"Duplicate reference trial {key}")
        left[key] = row
    seen = set()
    worst = 0.0
    for b in samples(path):
        key = tuple(b["id"])
        a = left[key]
        if key in seen:
            raise ValueError(f"Duplicate {key} in {path}")
        seen.add(key)
        if not a.get("input_sha256") or a["input_sha256"] != b.get("input_sha256"):
            raise ValueError(f"{path.name}: {key} uses different prepared input")
        for field in (
            "prediction",
            "tokens_hash",
            "correct",
            "format_failure",
            "truncated",
            "status",
            "mutation",
        ):
            if a.get(field) != b.get(field):
                raise ValueError(f"{path.name}: {key} differs in {field}")
        for x, y in zip(a.get("scores", []), b.get("scores", []), strict=True):
            if x == y:
                continue
            if (
                x is None
                or y is None
                or not math.isclose(x, y, abs_tol=1e-5, rel_tol=1e-5)
            ):
                raise ValueError(f"{path}: candidate score differs at {key}")
            worst = max(worst, abs(x - y))
    if seen != left.keys():
        raise ValueError(f"Missing paired requests in {path}")
    return worst


def table(out, name, rows):
    if rows:
        with (out / (name + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def telemetry(file, workers):
    from datetime import datetime

    intervals = [interval for w in workers for interval in w.get("intervals", [])]
    by_phase = defaultdict(list)
    util = []
    memory = []
    previous_power = {}
    energy = []
    with file.open() as f:
        for row in csv.reader(f):
            if len(row) != 5:
                continue
            timestamp = datetime.strptime(
                row[0].strip(), "%Y/%m/%d %H:%M:%S.%f"
            ).timestamp()
            for phase in ("load", "steady"):
                if any(
                    name == phase and low <= timestamp <= high
                    for name, low, high in intervals
                ):
                    try:
                        by_phase[phase].append(float(row[2]))
                    except ValueError:
                        pass
            try:
                watts = float(row[4])
                if row[1] in previous_power:
                    last_time, last_power = previous_power[row[1]]
                    energy.append((timestamp - last_time) * (watts + last_power) / 2)
                previous_power[row[1]] = (timestamp, watts)
            except ValueError:
                previous_power.pop(row[1], None)
            for target, value in zip((util, memory), row[2:4]):
                try:
                    target.append(float(value))
                except ValueError:
                    pass
    return {
        **{
            p + "_busy_pct": statistics.mean(by_phase[p]) if by_phase[p] else None
            for p in ("load", "steady")
        },
        "gpu_busy_mean_pct": statistics.mean(util) if util else None,
        "gpu_peak_mib": max(memory, default=None),
        "energy_sampled_j": sum(energy) if energy else None,
    }


def performance(out, docs):
    grouped = defaultdict(list)
    for path, m in docs:
        a = m["options"]
        if a["task"] in ACTIVE_TASKS and a["study"] in ("bench", "long"):
            if (
                a["model"] in LLAMA_MODELS
                and a["task"] != "hellaswag"
                and m.get("chat_template_policy") != CHAT_TEMPLATE_POLICY
            ):
                raise ValueError(f"{path.name} still uses the legacy chat template")
            grouped[a["model"], a["task"], a["study"], a["round"]].append((path, m))
    runs = []
    serial_refs = {}
    for (model, task, study, rnd), group in sorted(grouped.items()):
        serial = next(
            (
                p
                for p, m in group
                if m["gpus"] == m["options"]["replicas"] == m["options"]["chunks"] == 1
                and m["options"]["storage"] == "dpc"
                and m["options"]["schedule"] == "static"
            ),
            None,
        )
        if serial is None:
            raise ValueError(f"Missing static serial baseline for {model}, {task}, {study}, round {rnd}")
        first = serial_refs.setdefault((model, task, study), serial)
        if serial != first:
            equivalent(first, serial)
        for path, m in group:
            a = m["options"]
            difference = equivalent(serial, path)
            workers = [json.loads(f.read_text()) for f in path.glob("time-*.json")]
            nworkers = m["gpus"] * a["replicas"]
            if sorted(w["worker"] for w in workers) != list(range(nworkers)):
                raise ValueError(f"{path}: missing or duplicate worker timings")
            ev = [v["phases"]["eval"] for v in workers]
            rows = list(samples(path))
            if len(rows) != (2048 if study == "long" else 512):
                raise ValueError(f"{path}: incomplete timing panel")
            runs.append(
                dict(
                    model=model,
                    task=task,
                    study=study,
                    round=rnd,
                    gpus=m["gpus"],
                    replicas=a["replicas"],
                    chunks=a["chunks"],
                    schedule=a["schedule"],
                    storage=a["storage"],
                    job=m["job"],
                    node=m["node"],
                    wall_s=m["wall"],
                    stage_s=m["stage"],
                    gpu_h=m["gpu_hours"],
                    requests=len(rows),
                    requests_s=len(rows) / m["wall"],
                    max_score_error=difference,
                    **{
                        k + "_s": sum(r[k] for r in rows) / m["wall"]
                        for k in ("input_tokens", "output_tokens", "scored_tokens")
                    },
                    eval_max_s=max(ev),
                    imbalance=max(ev) / statistics.mean(ev),
                    cpu_s=sum(w["cpu_s"] for w in workers),
                    peak_rss_kib=max(w["peak_rss_kib"] for w in workers),
                    process_gpu_peak=max(w["gpu_peak_bytes"] for w in workers),
                    write_bytes=sum(w["bytes"] for w in workers),
                    **{
                        phase + "_max_s": max(w["phases"][phase] for w in workers)
                        for phase in ("load", "warmup", "fault", "write")
                    },
                    stage_copy_mib_s=None,
                    **telemetry(path / "gpu.csv", workers),
                )
            )
    table(out, "timings", runs)
    groups = defaultdict(list)
    for r in runs:
        k = tuple(
            r[x]
            for x in (
                "model",
                "task",
                "study",
                "replicas",
                "gpus",
                "chunks",
                "schedule",
                "storage",
            )
        )
        groups[k].append(r["wall_s"])
    scaling = []
    for k, times in groups.items():
        model, task, study, r, g, ch, s, d = k
        if len(times) != 5:
            raise ValueError(f"Need five rounds for {k}")
        base = groups.get((model, task, study, r, 1, 1, "static", "dpc"))
        if not base or len(base) != 5:
            raise ValueError(f"Missing one-GPU baseline at fixed replica count for {k}")
        speed = statistics.median(base) / statistics.median(times)
        scaling.append(
            dict(
                model=model,
                task=task,
                study=study,
                replicas=r,
                gpus=g,
                chunks=ch,
                schedule=s,
                storage=d,
                seconds=statistics.median(times),
                min_s=min(times),
                max_s=max(times),
                speedup=speed,
                efficiency=speed / g,
                combined_from_one_replica=statistics.median(
                    groups[model, task, study, 1, 1, 1, "static", "dpc"]
                )
                / statistics.median(times),
            )
        )
    table(out, "scaling", scaling)
    return scaling


def bootstrap(values, subjects):
    # Resample questions within their subject; give each subject equal weight.
    gen = np.random.default_rng(20261208)
    groups = defaultdict(list)
    for v, s in zip(values, subjects, strict=True):
        groups[s].append(v)
    draws = np.zeros(2000)
    for group in groups.values():
        draws += gen.choice(group, size=(2000, len(group))).mean(axis=1) / len(groups)
    return draws


def reliability(out, docs):
    by = defaultdict(list)
    for path, m in docs:
        a = m["options"]
        by[a["model"], a["task"], a["format"], a["study"], a["group"]].append(path)
    available = {key[:3] for key in by}
    metrics = []
    complete = 0
    for model in MODELS:
        for task in ACTIVE_TASKS:
            for fmt in FORMATS:
                clean = {}
                for path in by[model, task, fmt, "clean", ""]:
                    for r in samples(path):
                        i = r["id"][0]
                        if i in clean:
                            raise ValueError("Duplicate clean input")
                        clean[i] = r
                if (model, task, fmt) not in available:
                    continue
                if set(clean) != set(range(TASKS[task][1])):
                    raise ValueError(f"Missing clean baseline for {model}/{task}/{fmt}")
                all_clean = list(clean.values())
                subject_scores = defaultdict(list)
                for r in all_clean:
                    subject_scores[r["subject"]].append(r["correct"])
                metrics.append(
                    dict(
                        model=model,
                        task=task,
                        format=fmt,
                        study="clean",
                        group="",
                        n=len(clean),
                        accuracy=statistics.mean(r["correct"] for r in all_clean),
                        macro_accuracy=statistics.mean(
                            statistics.mean(v) for v in subject_scores.values()
                        ),
                        loss=None,
                        lo=None,
                        hi=None,
                        correct_to_wrong=None,
                        format_fail=statistics.mean(
                            r["format_failure"] for r in all_clean
                        ),
                        truncated=statistics.mean(r["truncated"] for r in all_clean),
                    )
                )
                complete += 1
                for study, group in [("W1", ""), ("W3", "")] + [
                    ("W2", g) for g in GROUPS
                ]:
                    paths = by[model, task, fmt, study, group]
                    if not paths:
                        continue
                    panel = dict(records(task, study))
                    mask = defaultdict(set)
                    sums = defaultdict(int)
                    fail = trunc = harm = 0
                    for path in paths:
                        for r in samples(path):
                            i, k = r["id"]
                            if (
                                i not in panel
                                or not 0 <= k < repeats(study)
                                or k in mask[i]
                            ):
                                raise ValueError("Unexpected trial")
                            mask[i].add(k)
                            if not r.get("input_sha256") or r["input_sha256"] != clean[i].get("input_sha256"):
                                raise ValueError(f"{path.name}: {i} differs from clean input")
                            sums[i] += r["correct"]
                            fail += r["format_failure"]
                            trunc += r["truncated"]
                            harm += clean[i]["correct"] and not r["correct"]
                    n = sum(map(len, mask.values()))
                    if n != len(panel) * repeats(study):
                        raise ValueError(f"Incomplete {model}/{task}/{fmt}/{study}/{group}")
                    ids = sorted(panel)
                    subjects = [clean[i]["subject"] for i in ids]
                    values = np.array(
                        [clean[i]["correct"] - sums[i] / repeats(study) for i in ids]
                    )
                    lo, hi = np.quantile(bootstrap(values, subjects), [0.025, 0.975])
                    accuracy = sum(sums.values()) / n
                    metrics.append(
                        dict(
                            model=model,
                            task=task,
                            format=fmt,
                            study=study,
                            group=group,
                            n=n,
                            accuracy=accuracy,
                            macro_accuracy=accuracy,
                            loss=float(values.mean()),
                            lo=lo,
                            hi=hi,
                            correct_to_wrong=harm / n,
                            format_fail=fail / n,
                            truncated=trunc / n,
                        )
                    )
                    complete += 1
    table(out, "reliability", metrics)
    return complete


def validate_runs(docs, full):
    """A subset may omit entire cells, never a shard or round within one."""
    if not docs:
        raise ValueError("No completed replay runs found")
    if len({m["runtime"] for _, m in docs}) != 1:
        raise ValueError("Do not mix replay code versions")
    timed, quality = defaultdict(list), defaultdict(list)
    for path, m in docs:
        a = m["options"]
        if a["model"] not in MODELS or a["task"] not in TASKS or a["format"] not in FORMATS:
            raise ValueError(f"Unsupported run at {path}")
        if a["study"] not in ("W1", "W2", "W3", "clean", "bench", "long"):
            raise ValueError(f"Unsupported study at {path}")
        if a["study"] in ("W2", "long") and (a["model"] not in ("q8", "l8") or a["task"] != "ai2_arc"):
            raise ValueError(f"Wrong model or task at {path}")
        if a["study"] not in ("clean", "W3") and a["format"] != "BF16":
            raise ValueError(f"Wrong format at {path}")
        if (a["group"] not in GROUPS if a["study"] == "W2" else a["group"] != ""):
            raise ValueError(f"Wrong group at {path}")
        if m.get("chat_template_policy") != CHAT_TEMPLATE_POLICY:
            raise ValueError(f"Wrong prompt policy at {path}")
        if (a["chunks"], a["schedule"], a["storage"]) != (1, "static", "dpc"):
            raise ValueError(f"Unexpected experiment at {path}")
        if a["study"] in ("bench", "long"):
            if m["gpus"] not in (1, 2, 4) or a["replicas"] not in (1, 2, 4):
                raise ValueError(f"Unexpected layout at {path}")
            key = (a["model"], a["task"], a["study"], m["gpus"], a["replicas"])
            timed[key].append(a["round"])
        else:
            key = (a["model"], a["task"], a["study"], a["format"], a["group"])
            quality[key].append((a["shards"], a["shard"]))
    for key, rounds in timed.items():
        if sorted(rounds) != list(range(5)):
            raise ValueError(f"Missing or duplicate rounds for {key}")
        if (*key[:3], 1, 1) not in timed or (*key[:3], 1, key[-1]) not in timed:
            raise ValueError(f"Missing serial or fixed-replica baseline for {key}")
    for key, pieces in quality.items():
        if (*key[:2], "clean", key[3], "") not in quality:
            raise ValueError(f"Missing matching clean baseline for {key}")
        n = pieces[0][0]
        if sorted(pieces) != [(n, i) for i in range(n)]:
            raise ValueError(f"Missing or duplicate shards for {key}")
    if full and (len(timed), len(quality)) != (180, 178):
        raise ValueError("Full report requires 180 timing cells and 178 quality cells")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("report"))
    p.add_argument("--full", action="store_true", help="Require the entire paper design")
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Choose an empty output directory for fresh summaries")
    a.out.mkdir(parents=True, exist_ok=True)
    docs = list(results())
    validate_runs(docs, a.full)
    scaling = performance(a.out, docs)
    count = reliability(a.out, docs)
    save(
        a.out / "coverage.json",
        dict(
            complete_reliability_cells=count,
            full_design=(count == 178 and len(scaling) == 180),
            active_tasks=ACTIVE_TASKS,
            expected=len(MODELS) * len(TASKS) * (2 * len(FORMATS) + 1) + 2 * len(GROUPS),
            completed_run_dirs=len(docs),
            five_round_performance_cells=len(scaling),
        ),
    )


if __name__ == "__main__":
    main()
