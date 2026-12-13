"""Small CPU checks for bit storage, restoration, and ARC scoring."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import torch
from torch import nn
from faults import flip
from model import PackedLinear
from evaluate import score_arc


def check():
    torch.set_num_threads(1)
    for dtype in (torch.float16, torch.bfloat16):
        model = nn.Module()
        model.layer = nn.Linear(128, 2, bias=False, dtype=dtype)
        model.layer.weight.data.fill_(1.)
        before = model.layer.weight.detach().view(torch.int16).clone()
        for bit in (0, 10, 14, 15):
            d = {"parameter": "layer.weight", "row": 0, "column": 0, "bits": {"16": bit}}
            with flip(model, d) as m:
                assert (m["before"] ^ m["after"]).bit_count() == 1
                assert (int(model.layer.weight.view(torch.int16)[0, 0]) & 65535) == m["before"] ^ (1 << bit)
            assert torch.equal(before, model.layer.weight.view(torch.int16)) and m["restored"]
        try:
            with flip(model, d):
                raise ValueError("synthetic forward failure")
        except ValueError:
            pass
        assert torch.equal(before, model.layer.weight.view(torch.int16))
    model = nn.Module()
    model.norm = nn.LayerNorm(128, dtype=torch.bfloat16)
    d = {"parameter": "norm.weight", "row": 127, "column": 0, "bits": {"16": 14}}
    before = model.norm.weight.detach().view(torch.int16).clone()
    with flip(model, d) as m:
        assert (m['before'] ^ m['after']).bit_count() == 1
        assert not torch.equal(before, model.norm.weight.view(torch.int16))
    assert torch.equal(before, model.norm.weight.view(torch.int16)) and m['restored']
    model = nn.Module()
    codes = torch.ones(2, 128, dtype=torch.int8)
    model.layer = PackedLinear(codes.view(torch.uint8).clone(), torch.full((2, 1), 0.125))
    x = torch.zeros(1, 128, dtype=torch.bfloat16)
    x[0, 0] = 1
    original = model.layer.payload.clone()
    for bit in range(8):
        d = {"parameter": "layer.weight", "row": 0, "column": 0, "bits": {"8": bit}}
        with flip(model, d):
            raw = 1 ^ (1 << bit)
            value = (raw - 256 if raw >= 128 else raw) * .125
            assert float(model.layer(x)[0, 0]) == value
            assert float(model.layer(x)[0, 0]) == value  # Mutation persists across forwards.
        assert torch.equal(model.layer.payload, original)
    record = {"choices": ["red", "blue"], "answer_index": 1, "mc_scoring_rule": "letter_or_exact_option_v2"}
    for answer in ("B", "(B)", "Answer: B", "B. blue"):
        assert score_arc(record, answer)["scores"]["Accuracy"] == 1
    assert score_arc(record, "B. red")["format_failure"]
    print("Passed CPU checks for mutation, restoration, INT8 forward and ARC scoring.")


if __name__ == "__main__":
    check()
