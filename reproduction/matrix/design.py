"""Frozen six-model experiment design. Paths to immutable v2 assets come from config_v2."""

import hashlib
import json
import os
import random
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CONFIG = BASE / "config_v2.json"
# The bundled ARC panel and tiny CPU tests work without a checkpoint.
V2 = json.loads(CONFIG.read_text()) if CONFIG.exists() else {
    "model": str(BASE / "assets/qwen3-8b"), "root": str(BASE / "local/v2"),
    "checkpoint": str(BASE / "assets/w8")
}
ASSETS = BASE / "assets"
METADATA = BASE.parent / "results/metadata"
ROOT = Path(
    os.environ.get("MATRIX_ROOT", str(Path(V2["root"]).parent / "six-model-v1"))
)
MODELS = {
    "q17": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    "q4": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "q8": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "l1": (
        "meta-llama/Llama-3.2-1B-Instruct",
        "9213176726f574b556790deb65791e0c5aa438b6",
    ),
    "l3": (
        "meta-llama/Llama-3.2-3B-Instruct",
        "0cb88a4f764b7a12671c53f0838cd831a0843b95",
    ),
    "l8": (
        "meta-llama/Llama-3.1-8B-Instruct",
        "0e9e39f249a16976918f6564b8830bc894c89659",
    ),
}
TASKS = {
    "ai2_arc": ("test", 1172, 500),
    "hellaswag": ("validation", 10042, 500),
    "mmlu": ("test", 14042, 570),
}
CHAT_TEMPLATE_POLICY = "omit-llama-date-lines-v1"
LLAMA_MODELS = ("l1", "l3", "l8")
FORMATS = ("BF16", "FP16", "RTN-W8")
PROJECTIONS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
GROUPS = (
    [f"depth{i}" for i in range(3)] + list(PROJECTIONS) + [f"bit{i}" for i in range(16)]
)


def paths(model):
    if model == "q8":
        return Path(V2["model"]), Path(V2["checkpoint"])
    base = ROOT / "models" / MODELS[model][1]
    return base / "source", base / "w8"


def rng(*keys):
    return random.Random(hashlib.sha256(json.dumps(keys).encode()).digest())


def records(task, study):
    split, n, count = TASKS[task]
    pilot = study == "warmup"
    if pilot:
        split = "dev" if task == "mmlu" else "train"
    file = ASSETS / "datasets" / task / (split + ".jsonl")
    with file.open() as stream:
        rows = [json.loads(line) for line in stream]
    if pilot:
        chosen = rng(task, "pilot").sample(range(len(rows)), 32)
    else:
        if len(rows) != n:
            raise ValueError(f"{task}: expected {n} rows")
        chosen = list(range(n))
        if study != "clean":
            chosen = json.loads((METADATA / "fault_panels.json").read_text())[task]
            if (len(chosen) != count or len(set(chosen)) != count
                    or any(type(i) is not int or not 0 <= i < n for i in chosen)):
                raise ValueError(f"{task}: invalid frozen panel")
            rng(task, "panel").shuffle(chosen)
            if study in ("bench", "W2"):
                chosen = chosen[:128]
            if study == "long":
                chosen = chosen[:256]
    return [(i, rows[i]) for i in chosen]


def repeats(study):
    return {"W1": 20, "W3": 20, "W2": 8, "bench": 4, "long": 8, "clean": 1}[
        study
    ]


def save(path, obj):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    temp.replace(path)
