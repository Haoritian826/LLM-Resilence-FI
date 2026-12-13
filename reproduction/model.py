"""Three inference configurations, extracted from the frozen SoftError W3 implementation."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

OVERRIDES = {"use_model_defaults": False, "do_sample": False, "num_beams": 1,
             "repetition_penalty": 1.0, "no_repeat_ngram_size": 0}


class PackedLinear(nn.Module):
    def __init__(self, payload, scale):
        super().__init__()
        self.register_buffer("payload", payload)
        self.register_buffer("scale", scale)

    def weight_for_forward(self):
        codes = self.payload.view(torch.int8).reshape(*self.scale.shape, 128)
        return (codes.float() * self.scale.unsqueeze(-1)).flatten(1).to(torch.bfloat16)

    def forward(self, x):
        return F.linear(x, self.weight_for_forward())


class Engine:
    def __init__(self, cfg, format):
        if not torch.cuda.is_available():
            raise RuntimeError("Run inference inside a GPU Slurm allocation")
        torch.set_num_threads(1)
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        self.dtype = torch.float16 if format == "FP16" else torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg["model"], dtype=self.dtype, local_files_only=True,
            attn_implementation="eager", device_map={"": 0}).eval()
        if format == "RTN-W8":
            from matrix.design import PROJECTIONS
            expected = {("self_attn." if k in PROJECTIONS[:4] else "mlp.") + k
                        for k in PROJECTIONS}
            for i, block in enumerate(self.model.model.layers):
                tensors = load_file(str(Path(cfg["checkpoint"]) / f"block-{i:02}.safetensors"), device="cuda:0")
                if set(tensors) != {name + suffix for name in expected for suffix in (".scale", ".payload")}:
                    raise ValueError(f"Incomplete INT8 projection set in layer {i}")
                for name in sorted(expected):
                    block.set_submodule(name, PackedLinear(tensors[name + ".payload"], tensors[name + ".scale"]))
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
        old = self.model.generation_config
        generation = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
            bos_token_id=old.bos_token_id, eos_token_id=old.eos_token_id, pad_token_id=old.pad_token_id,
            repetition_penalty=1., no_repeat_ngram_size=0, renormalize_logits=False)
        self.generation, _ = self.model._prepare_generation_config(generation, **OVERRIDES)
        self.eos = generation.eos_token_id
        if isinstance(self.eos, int):
            self.eos = [self.eos]
