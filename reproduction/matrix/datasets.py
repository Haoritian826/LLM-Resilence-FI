"""Convert local pinned HellaSwag and MMLU Parquet splits for replay."""
import argparse
import hashlib
import json
from pathlib import Path

from .design import ASSETS, METADATA


def convert(task, source):
    import pyarrow.parquet as pq

    names = {"hellaswag": "HellaSwag", "mmlu": "MMLU"}
    sources = json.loads((METADATA / "dataset_sources.json").read_text())
    hashes = sources[names[task]]["files"]
    dest = ASSETS / "datasets" / task
    dest.mkdir(parents=True, exist_ok=True)
    for name, digest in hashes.items():
        if not name.endswith(".parquet"):
            continue
        file = source / name
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong dataset revision or file: {file}")
        target = dest / (file.name.split("-")[0] + ".jsonl")
        payload = b"".join(
            (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
            for row in pq.read_table(file).to_pylist()
        )
        if hashlib.sha256(payload).hexdigest() != hashes[target.name]:
            raise ValueError(f"Converted split does not match the paper: {target.name}")
        if target.exists():
            if target.read_bytes() != payload:
                raise FileExistsError(f"Refusing to overwrite {target}")
        else:
            with target.open("xb") as stream:
                stream.write(payload)
        print(f"Verified {task}/{target.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("hellaswag", "mmlu"))
    parser.add_argument("source", type=Path, help="Root of the local dataset snapshot")
    args = parser.parse_args()
    convert(args.task, args.source)
