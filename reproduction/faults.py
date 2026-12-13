"""Single-bit storage mutations adapted from SoftError W3 Engine.flip."""
from contextlib import contextmanager
import math

import torch


@contextmanager
def flip(model, assignment, apply=True):
    if assignment is None:
        yield None
        return
    layer = model.get_submodule(assignment["parameter"].removesuffix(".weight"))
    row, column = assignment["row"], assignment["column"]
    integer = hasattr(layer, "payload")
    width = 8 if integer else 16
    data = layer.payload if integer else layer.weight.detach().view(torch.int16)
    coordinate = (row, column) if data.ndim == 2 else (row,)
    bit = assignment["bits"][str(width)]
    original = data[coordinate].clone()
    unsigned_mask = (1 << width) - 1
    before = int(original.item()) & unsigned_mask
    after = before ^ ((1 << bit) if apply else 0)

    def scalar():
        if integer:
            q = int(data[row, column].item())
            return (q - 256 if q >= 128 else q) * float(layer.scale[row, column // 128].item())
        return float(layer.weight[coordinate].item())

    mutation = {"draw": assignment, "bit": bit, "before": before, "after": after,
                "before_value": repr(scalar()), "applied": apply, "restored": False}
    try:
        data[coordinate].fill_(after - 65536 if width == 16 and after >= 32768 else after)
        if (int(data[coordinate].item()) & unsigned_mask) != after:
            raise RuntimeError("Bit write failed")
        mutation.update(after_value=repr(scalar()), nonfinite=not math.isfinite(scalar()))
        yield mutation
    finally:
        persisted = (int(data[coordinate].item()) & unsigned_mask) == after
        data[coordinate].copy_(original)
        mutation.update(restored=torch.equal(data[coordinate], original), persisted=persisted)
        if not mutation["restored"] or not persisted:
            raise RuntimeError("Fault persistence or restoration failed")
