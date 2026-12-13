"""Fast matrix-design, scoring and storage correctness checks; no model downloads."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from faults import flip
from model import PackedLinear

from .design import GROUPS, MODELS, PROJECTIONS, paths, records, repeats
from .tasks import DATE_LINES, chat_template, evaluate, inputs
from .work import assignment, registry


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module() for _ in range(3)])
        for layer in self.model.layers:
            for n in PROJECTIONS:
                setattr(layer, n, nn.Linear(128, 8, bias=False))

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, use_cache):
        logits = torch.zeros((1, input_ids.shape[1], 16))
        logits[:, :, 3] = 4.0
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids, **kwargs):
        return torch.cat((input_ids, torch.tensor([[3, 4]])), 1)


class Tokenizer:
    def get_chat_template(self):
        return "".join(DATE_LINES) + "{{- messages[0].content }}"

    def encode(self, s, **kw):
        return [3] if s.strip() == "B" else [2]

    def apply_chat_template(self, *args, **kwargs):
        assert kwargs["chat_template"] == "{{- messages[0].content }}"
        return [1, 2]

    def decode(self, ids, **kw):
        return self.text


def check_chat_dates():
    from transformers import AutoTokenizer
    from transformers.utils import chat_template_utils

    row = dict(records("ai2_arc", "clean"))[115]
    for model in MODELS:
        tokenizer = AutoTokenizer.from_pretrained(paths(model)[0], local_files_only=True)
        engine = SimpleNamespace(tokenizer=tokenizer)
        with patch.object(chat_template_utils, "datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 9, 23, 59)
            before = inputs(engine, "ai2_arc", row)[0]
            clock.now.return_value = datetime(2026, 12, 10, 0, 1)
            after = inputs(engine, "ai2_arc", row)[0]
        assert before == after, f"Chat input changes at midnight for {model}"
        decoded = tokenizer.decode(before)
        assert "Today Date:" not in decoded
        assert "Cutting Knowledge Date:" not in decoded
        assert chat_template(tokenizer.get_chat_template())


def check_coverage():
    from .design import CHAT_TEMPLATE_POLICY
    from .report import validate_runs

    def run(study, round_id=0, gpus=1, shards=1, shard=0):
        opts = dict(model="q8", task="ai2_arc", format="BF16", study=study, group="",
                    chunks=1, schedule="static", storage="dpc", replicas=1,
                    round=round_id, shards=shards, shard=shard)
        return "test", dict(options=opts, gpus=gpus, runtime="test",
                            chat_template_policy=CHAT_TEMPLATE_POLICY)

    serial = [run("long", i) for i in range(5)]
    parallel = [run("long", i, gpus=4) for i in range(5)]
    validate_runs(serial + parallel, False)
    validate_runs([run("clean"), run("W1")], False)
    for docs, full in [(serial, True), (serial[:-1], False), (serial + serial[:1], False),
                       (parallel, False), ([run("W1")], False),
                       ([run("clean"), run("W1", shards=2)], False)]:
        try:
            validate_runs(docs, full)
        except ValueError:
            continue
        raise AssertionError("Incomplete or duplicate data accepted")
    print("Rejected incomplete, duplicate and unpaired runs.")


def main():
    check_coverage()
    import sys
    if "--tokenizers" in sys.argv:
        check_chat_dates()
    engine = SimpleNamespace(
        model=TinyLM(), tokenizer=Tokenizer(), generation=None, eos=[4]
    )
    pools = registry(engine)
    bits = [assignment(pools, "q8", "ai2_arc", "W2", f"bit{i}", 0, 0) for i in range(16)]
    assert len({(d["parameter"], d["row"], d["column"]) for d in bits}) == 1
    assert [d["bits"]["16"] for d in bits] == list(range(16))
    for group in GROUPS:
        d = assignment(pools, "q8", "ai2_arc", "W2", group, 0, 0)
        with flip(engine.model, d) as m:
            assert (m["before"] ^ m["after"]).bit_count() == 1
        assert m["restored"]
    engine.model.model.layers[0].q_proj = PackedLinear(
        torch.zeros(8, 128, dtype=torch.uint8), torch.ones(8, 1)
    )
    fixed = dict(
        parameter="model.layers.0.q_proj.weight", row=3, column=51, bits={"8": 7}
    )
    with flip(engine.model, fixed) as m:
        assert (
            m["after"] == 128
            and engine.model.model.layers[0].q_proj.weight_for_forward()[3, 51] == -128
        )
    assert m["restored"]
    for task, row, text in [
        (
            "ai2_arc",
            dict(
                question="?",
                choices=dict(text=["a", "b"], label=["1", "2"]),
                answerKey="2",
            ),
            "B",
        ),
        ("hellaswag", dict(ctx="X", endings=["A", "B", "C", "D"], label="1"), ""),
        ("mmlu", dict(question="?", choices=["a", "b", "c", "d"], answer=1), ""),
    ]:
        engine.tokenizer.text = text
        pred = evaluate(engine, task, row, inputs(engine, task, row))
        assert pred["correct"], (task, pred)
    for study, size in (("bench", 512), ("long", 2048)):
        questions = records("ai2_arc", study)
        assert len(questions) * repeats(study) == size
        for workers in (1, 2, 4, 8, 16):
            ids = [i for j in range(workers) for i, _ in questions[j::workers]]
            assert len(ids) == len(set(ids)) == len(questions)
    # Compare enumeration by worker with enumeration in serial panel order.
    serial = {i: assignment(pools, "q8", "ai2_arc", "long", "", i, 0)
              for i, _ in questions}
    parallel = {i: assignment(pools, "q8", "ai2_arc", "long", "", i, 0)
                for j in range(16) for i, _ in questions[j::16]}
    assert serial == parallel
    # Replacing a projection by its packed payload preserves logical coordinates.
    assert assignment(pools, "q8", "ai2_arc", "long", "", 135, 0) == assignment(
        registry(engine), "q8", "ai2_arc", "long", "", 135, 0)
    print("Three scoring protocols, bit mapping, draws and ARC partitions passed.")


if __name__ == "__main__":
    main()
