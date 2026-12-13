"""Task protocols shared by clean, faulty, warmup and performance measurements."""

import hashlib
import re
from functools import lru_cache
from string import ascii_uppercase

import torch

from evaluate import score_arc
from model import OVERRIDES

DATE_SETUP = re.compile(
    r"(?m)^\{%- if not date_string is defined %\}\n"
    r"(?:[ \t]+[^\n]*\n)+\{%- endif %\}\n"
)
DATE_LINES = (
    '{{- "Cutting Knowledge Date: December 2023\\n" }}\n',
    '{{- "Today Date: " + date_string + "\\n\\n" }}\n',
)


@lru_cache(maxsize=None)
def chat_template(template):
    # The pinned Llama tokenizers place both dates in the system section.
    if all(line in template for line in DATE_LINES):
        template = DATE_SETUP.sub("", template, count=1)
        for line in DATE_LINES:
            template = template.replace(line, "", 1)
    if any(marker in template for marker in ("strftime_now", "Today Date:", "Cutting Knowledge Date:")):
        raise ValueError("Chat template contains unsupported date metadata")
    return template


def inputs(engine, task, row):
    t = engine.tokenizer
    if task == "hellaswag":
        return (
            t.encode(row["ctx"].rstrip(), add_special_tokens=True),
            row["endings"],
            int(row["label"]),
        )
    question = row["question"]
    choices = row["choices"]
    if task == "ai2_arc":
        gold = choices["label"].index(row["answerKey"])
        choices = choices["text"]
    else:
        gold = int(row["answer"])
    prompt = (
        question
        + "\n"
        + "\n".join(f"{ascii_uppercase[i]}. {v}" for i, v in enumerate(choices))
    )
    prompt += "\nRespond with the option letter only."
    ids = t.apply_chat_template(
        [{"role": "user", "content": prompt}],
        chat_template=chat_template(t.get_chat_template()),
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return ids, list("ABCD") if task == "mmlu" else [], gold


@torch.inference_mode()
def evaluate(engine, task, row, prepared):
    device = engine.model.get_input_embeddings().weight.device
    ids, candidates, gold = prepared
    result = {
        "input_tokens": len(ids),
        "output_tokens": 0,
        "scored_tokens": 0,
        "status": "completed",
        "format_failure": False,
        "truncated": False,
    }
    if candidates:
        scores = []
        for candidate in candidates:
            suffix = engine.tokenizer.encode(
                " " + candidate.strip(), add_special_tokens=False
            )
            seq = torch.tensor([ids + suffix], device=device)
            logits = (
                engine.model(input_ids=seq, use_cache=False)
                .logits[0, len(ids) - 1 : -1]
                .float()
            )
            lp = logits.log_softmax(-1).gather(1, seq[0, len(ids) :, None]).sum().item()
            scores.append(lp / len(suffix) if task == "hellaswag" else lp)
            result["scored_tokens"] += len(suffix)
        import math

        finite = all(map(math.isfinite, scores))
        prediction = max(range(len(scores)), key=scores.__getitem__) if finite else None
        result.update(
            scores=[s if math.isfinite(s) else None for s in scores],
            status="completed" if finite else "nonfinite",
            input_tokens=len(ids) * len(scores),
        )
    else:
        x = torch.tensor([ids], device=device)
        y = engine.model.generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            generation_config=engine.generation,
            max_new_tokens=16,
            **OVERRIDES,
        )[0, len(ids) :]
        tokens = y.tolist()
        text = engine.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        scored = score_arc(
            {
                "choices": row["choices"]["text"],
                "answer_index": gold,
                "mc_scoring_rule": "letter_or_exact_option_v2",
            },
            text,
        )
        prediction = (
            ascii_uppercase.index(scored["parsed_answer"])
            if not scored["format_failure"]
            else None
        )
        result.update(
            tokens_hash=hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest(),
            output_tokens=len(tokens),
            truncated=tokens[-1] not in engine.eos,
            format_failure=prediction is None,
        )
    result.update(
        correct=int(prediction == gold),
        prediction=str(prediction) if prediction is not None else None,
    )
    return result
