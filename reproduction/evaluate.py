"""ARC answer parser used by matrix.tasks."""
import re
import string

LETTER = re.compile(r"(?:Answer:\s*)?(?:([A-Z])|\(([A-Z])\))\.?", re.I)
OPTION = re.compile(r"(?:Answer:\s*)?(?:([A-Z])[.):]|\(([A-Z])\))\s+(.+)", re.I | re.S)


def score_arc(record, text):
    if record["mc_scoring_rule"] != "letter_or_exact_option_v2":
        raise ValueError("ARC scoring rule changed")
    text = text.strip()
    match = LETTER.fullmatch(text)
    option = None if match else OPTION.fullmatch(text)
    match = match or option
    index, letter = -1, None
    if match:
        letter = (match.group(1) or match.group(2)).upper()
        index = string.ascii_uppercase.index(letter)
        if index >= len(record["choices"]):
            index = -1
        elif option:
            body = " ".join(option.group(3).split())
            expected = " ".join(record["choices"][index].split())
            if body not in (expected, expected + "."):
                index = -1
    return {"scores": {"Accuracy": float(index == record["answer_index"])},
            "format_failure": index < 0, "parsed_answer": letter}
