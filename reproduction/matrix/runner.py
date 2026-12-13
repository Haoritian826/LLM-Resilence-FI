"""Single-node launcher, correctness gates and trial-sharded workers."""

import argparse
import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

from .design import (
    CHAT_TEMPLATE_POLICY,
    FORMATS,
    GROUPS,
    METADATA,
    ASSETS,
    MODELS,
    ROOT,
    TASKS,
    paths,
    records,
    repeats,
    save,
)
from .work import assignment, registry


def worker(replica, a):
    import torch

    from faults import flip
    from model import Engine

    from .tasks import evaluate, inputs

    rank = int(os.environ.get("SLURM_PROCID", 0))
    size = int(os.environ.get("SLURM_NTASKS", 1))
    index = rank * a.replicas + replica
    workers = size * a.replicas
    out = Path(a.out)
    part = out / f"worker-{index}.jsonl"
    start = time.monotonic()
    rows = records(a.task, a.study)
    if a.study == "W2" and a.group not in GROUPS:
        raise ValueError("W2 needs a localization group")
    rows = rows[index::workers]
    # Production shards subdivide each worker. Timing always uses one shard.
    rows = rows[a.shard :: a.shards]
    if not rows:
        raise ValueError("Empty worker shard")
    phases = dict(load=0.0, warmup=0.0, eval=0.0, fault=0.0, write=0.0)
    temp = part.with_suffix(".partial")
    context = {"model": a.source, "checkpoint": a.quant}
    intervals = []
    with temp.open("w") as f:
        tick = time.monotonic()
        load_started = time.time()
        engine = Engine(context, a.format)
        if engine.generation.pad_token_id is None:
            engine.generation.pad_token_id = engine.eos[0]
        pools = registry(engine)
        torch.cuda.synchronize()
        intervals.append(("load", load_started, time.time()))
        phases["load"] += time.monotonic() - tick
        tick = time.monotonic()
        _, warm = records(a.task, "warmup")[0]
        cache = inputs(engine, a.task, warm)
        evaluate(engine, a.task, warm, cache)
        phases["warmup"] += time.monotonic() - tick
        run_started = time.time()
        for i, row in rows:
            prep = inputs(engine, a.task, row)
            input_sha256 = hashlib.sha256(
                json.dumps(prep[:2], ensure_ascii=False).encode()
            ).hexdigest()
            for r in range(repeats(a.study)):
                d = assignment(pools, a.model, a.task, a.study, a.group, i, r)
                tick = time.monotonic()
                # Keep one mutable word in effect across the entire request.
                with flip(engine.model, d) as mutation:
                    torch.cuda.synchronize()
                    begin = time.monotonic()
                    result = evaluate(engine, a.task, row, prep)
                    torch.cuda.synchronize()
                    sec = time.monotonic() - begin
                phases["eval"] += sec
                phases["fault"] += time.monotonic() - tick - sec
                result.update(
                    id=[i, r],
                    group=a.group,
                    input_sha256=input_sha256,
                    seconds=sec,
                    mutation=mutation,
                    subject=row.get("subject"),
                )
                tick = time.monotonic()
                f.write(json.dumps(result, allow_nan=False) + "\n")
                phases["write"] += time.monotonic() - tick
        intervals.append(("steady", run_started, time.time()))
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        f.flush()
        os.fsync(f.fileno())
    part_tmp_size = temp.stat().st_size
    temp.replace(part)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    save(
        out / f"time-{index}.json",
        dict(
            phases=phases,
            intervals=intervals,
            elapsed=time.monotonic() - start,
            cpu_s=usage.ru_utime + usage.ru_stime,
            peak_rss_kib=usage.ru_maxrss,
            bytes=part_tmp_size,
            gpu_peak_bytes=torch.cuda.max_memory_allocated(),
            worker=index,
        ),
    )


def launch(a):
    import fcntl

    if a.shards < 1 or not 0 <= a.shard < a.shards:
        raise ValueError("Invalid shard")
    ranks = int(os.environ.get("SLURM_NTASKS", 1))
    if ("SLURM_JOB_ID" not in os.environ or ranks not in (1, 2, 4)
            or int(os.environ.get("SLURM_JOB_NUM_NODES", 1)) != 1):
        raise ValueError("Use a single Slurm allocation with 1, 2 or 4 GPU tasks")
    src, quant = paths(a.model)
    meta = json.loads((METADATA / "assets.json").read_text())["datasets"][a.task]
    for split, digest in meta["hashes"].items():
        path = ASSETS / "datasets" / a.task / (split + ".jsonl")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Incorrect split or serialization: {path}")

    key = f"{a.model}-{a.task}-{a.format}-{a.study}-{a.group}-g{ranks}r{a.replicas}-c{a.chunks}-{a.schedule}-{a.storage}-{a.round}-{a.shard}of{a.shards}"
    out = ROOT / "runs" / key
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = hashlib.sha256()
        for file in [
            Path(__file__).with_name(n + ".py")
            for n in ("runner", "work", "design", "tasks")
        ] + [Path("model.py"), Path("faults.py"), Path("evaluate.py")]:
            identity.update(file.read_bytes())
        identity.update((METADATA / "fault_panels.json").read_bytes())
        fingerprint = identity.hexdigest()
        if (out / "complete.json").exists():
            raise FileExistsError("Completed run exists. Choose a fresh MATRIX_ROOT or round.")
        from importlib.metadata import version

        versions = {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "accelerate",
                "safetensors",
                "numpy",
                "tokenizers",
            )
        }
        save(out / "software.json", dict(python=sys.version, packages=versions))

        with (out / "hardware.txt").open("w") as hardware:
            for command in (
                [
                    "nvidia-smi",
                    "--query-gpu=name,uuid,driver_version,memory.total",
                    "--format=csv",
                ],
                ["nvidia-smi", "topo", "-m"],
                ["lscpu"],
            ):
                subprocess.run(command, stdout=hardware, stderr=hardware, check=False)
        # Includes launcher, loading, warmup, inference and output. Verification follows.
        tick = time.monotonic()
        cmd = [
            "srun",
            "--ntasks",
            str(ranks),
            "--gpus-per-task=1",
            "--gpu-bind=single:1",
            sys.executable,
            "-B",
            "-m",
            "matrix.runner",
            *sys.argv[1:],
            "--worker",
            "--out",
            str(out),
            "--source",
            str(src),
            "--quant",
            str(quant),
        ]
        gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES")
        with (out / "gpu.csv").open("w") as log:
            monitor = subprocess.Popen(
                [
                    "nvidia-smi",
                    *(["-i", gpu_ids] if gpu_ids else []),
                    "--query-gpu=timestamp,uuid,utilization.gpu,memory.used,power.draw",
                    "--format=csv,noheader,nounits",
                    "-l",
                    "1",
                ],
                stdout=log,
            )
            try:
                subprocess.run(cmd, check=True)
            finally:
                monitor.terminate()
                monitor.wait()
        wall = time.monotonic() - tick
        observed = set()
        for part in out.glob("worker-*.jsonl"):
            with part.open() as f:
                for line in f:
                    trial = tuple(json.loads(line)["id"])
                    if trial in observed:
                        raise ValueError("Duplicate trial")
                    observed.add(trial)
        panel = records(a.task, a.study)
        workers = ranks * a.replicas
        expected = {
            (i, r) for j in range(workers)
            for i, _ in panel[j::workers][a.shard::a.shards]
            for r in range(repeats(a.study))
        }
        if observed != expected:
            raise ValueError("Trial coverage mismatch")
        save(
            out / "complete.json",
            dict(
                options=vars(a),
                model=MODELS[a.model],
                gpus=ranks,
                job=os.environ["SLURM_JOB_ID"],
                node=os.uname().nodename,
                requests=len(observed),
                runtime=fingerprint,
                chat_template_policy=CHAT_TEMPLATE_POLICY,
                wall=wall,
                stage=0.0,
                gpu_hours=wall * ranks / 3600,
            ),
        )


def main():
    p = argparse.ArgumentParser()
    for key, choices in [
        ("model", MODELS),
        ("task", TASKS),
        ("format", FORMATS),
        ("study", ["clean", "W1", "W2", "W3", "bench", "long"]),
    ]:
        p.add_argument(key, choices=choices)
    p.add_argument("--group", default="")
    p.set_defaults(schedule="static", storage="dpc", chunks=1)
    for key, val in [
        ("replicas", 1),
        ("round", 0),
        ("shard", 0),
        ("shards", 1),
    ]:
        p.add_argument("--" + key, type=int, default=val)
    p.add_argument("--worker", action="store_true")
    for key in ("out", "source", "quant"):
        p.add_argument("--" + key)
    a = p.parse_args()
    if a.replicas not in (1, 2, 4) or a.round not in range(5):
        p.error("Use 1, 2 or 4 replicas and a round from 0 through 4")
    if a.study in ("W1", "W2", "bench", "long") and a.format != "BF16":
        p.error("This study uses BF16 only")
    if a.study in ("W2", "long") and (a.model not in ("q8", "l8") or a.task != "ai2_arc"):
        p.error("W2 and long use the two 8B models on ARC")
    if (a.study == "W2" and a.group not in GROUPS) or (a.study != "W2" and a.group):
        p.error("A valid group is required only for W2")
    if a.study in ("bench", "long") and a.shards != 1:
        p.error("A timing run must cover the full panel")
    if a.study not in ("bench", "long") and a.round:
        p.error("Use round 0 for quality studies")
    if not a.worker:
        launch(a)
    elif a.replicas == 1:
        worker(0, a)
    else:
        import torch.multiprocessing as mp

        mp.spawn(
            worker,
            args=(a,),
            nprocs=a.replicas,
        )


if __name__ == "__main__":
    main()
