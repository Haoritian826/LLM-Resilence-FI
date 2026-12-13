"""Model-specific storage registry and deterministic experiment assignments."""

import re

from .design import GROUPS, PROJECTIONS, rng


def registry(engine):
    all_weights = {}
    seen = set()
    for name, p in engine.model.named_parameters():
        if name.endswith(".weight") and p.ndim in (1, 2):
            storage = (p.data_ptr(), tuple(p.shape), p.stride())
            if storage in seen:
                continue
            seen.add(storage)
            all_weights[name] = tuple(p.shape)
    for name, m in engine.model.named_modules():
        if hasattr(m, "payload"):
            all_weights[name + ".weight"] = tuple(m.payload.shape)
    common = {n: s for n, s in all_weights.items() if n.split(".")[-2] in PROJECTIONS}
    layers = len(engine.model.model.layers)
    if len(common) != layers * 7:
        raise ValueError("Unexpected projection mapping")
    pools = {"W1": all_weights, "W3": common}
    for group in GROUPS:
        if group.startswith("depth"):
            pools[group] = {
                n: s
                for n, s in all_weights.items()
                if (m := re.match(r"model\.layers\.(\d+)\.", n))
                and 3 * int(m[1]) // layers == int(group[-1])
            }
        elif group.startswith("bit"):
            pools[group] = all_weights
        else:
            pools[group] = {
                n: s for n, s in common.items() if n.split(".")[-2] == group
            }
    import itertools
    import math

    return {
        key: (
            sorted(pool),
            list(itertools.accumulate(math.prod(pool[n]) for n in sorted(pool))),
            pool,
        )
        for key, pool in pools.items()
    }


def assignment(pools, model, task, study, group, i, r):
    import bisect

    if study == "clean":
        return None
    key = group if study == "W2" else "W1" if study == "W1" else "W3"
    seed_group = "bit" if key.startswith("bit") else key
    rand = rng(model, task, study, seed_group, i, r)
    names, ends, pool = pools[key]
    offset = rand.randrange(ends[-1])
    j = bisect.bisect_right(ends, offset)
    name = names[j]
    flat = offset - (ends[j - 1] if j else 0)
    shape = pool[name]
    row, col = divmod(flat, shape[-1]) if len(shape) == 2 else (flat, 0)
    bit16 = rand.randrange(16)
    bit8 = rand.randrange(8)
    if key.startswith("bit"):
        bit16 = int(key[3:])
    return {
        "parameter": name,
        "row": row,
        "column": col,
        "bits": {"16": bit16, "8": bit8},
    }
