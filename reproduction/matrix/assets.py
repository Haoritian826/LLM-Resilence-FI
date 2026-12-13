"""Stage one pinned checkpoint and build its group-128 RTN weights on a CPU allocation."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .design import MODELS, PROJECTIONS, paths


def prepare(model):
    import json

    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, target = paths(model)
    if model != "q8":
        repo, rev = MODELS[model]
        snapshot_download(
            repo,
            revision=rev,
            local_dir=str(source),
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"],
            ignore_patterns=["original/*"],
            max_workers=2,
        )
    depth = json.loads((source / "config.json").read_text())["num_hidden_layers"]
    if target.is_dir():
        if all((target / f"block-{i:02}.safetensors").is_file() for i in range(depth)):
            return
        raise ValueError(f"Incomplete INT8 checkpoint: {target}. Choose a fresh target.")
    target.parent.mkdir(parents=True, exist_ok=True)
    files = {}
    for shard in source.glob("*.safetensors"):
        with safe_open(str(shard), framework="pt") as store:
            files.update({k: shard for k in store.keys()})
    with TemporaryDirectory(dir=target.parent) as temp:
        out = Path(temp) / "weights"
        out.mkdir()
        for i in range(depth):
            block = {}
            for name in PROJECTIONS:
                local = ("self_attn." if name in PROJECTIONS[:4] else "mlp.") + name
                key = f"model.layers.{i}.{local}.weight"
                with safe_open(str(files[key]), framework="pt") as store:
                    weight = store.get_tensor(key).to(torch.bfloat16)
                groups = weight.float().reshape(weight.shape[0], -1, 128)
                peak = groups.abs().amax(-1)
                scale = torch.where(peak == 0, 1.0, peak / 127)
                codes = (
                    (groups / scale.unsqueeze(-1))
                    .round()
                    .clamp(-127, 127)
                    .to(torch.int8)
                )
                block[local + ".payload"] = codes.reshape(weight.shape).view(
                    torch.uint8
                )
                block[local + ".scale"] = scale
            save_file(block, str(out / f"block-{i:02}.safetensors"))
        out.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    prepare(p.parse_args().model)
