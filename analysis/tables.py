"""Write the paper's LaTeX table rows from the archived measurements."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'generated/Tables'


def rows(name, values):
    (TABLES / name).write_text(''.join(' & '.join(row) + r'\\%' + '\n' for row in values)
                               + r'\bottomrule' + '\n')


def signed(value):
    result = f'{value:.2f}'
    return '$' + result + '$' if value < 0 else result


def build(reliability, medians):
    TABLES.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ROOT / "results/metadata/assets.json").read_text())
    setup = []
    for code, label, size in [("q17","Qwen3","1.7B"), ("q4","Qwen3","4B"),
                              ("q8","Qwen3","8B"), ("l1","Llama 3.2","1B"),
                              ("l3","Llama 3.2","3B"), ("l8","Llama 3.1","8B")]:
        arch = meta["models"][code]["architecture"]
        setup.append([label, size, str(arch["num_hidden_layers"]), str(arch["hidden_size"]),
                      str(arch["num_attention_heads"])])
    rows("setup_models.tex", setup)
    rows("setup_tasks.tex", [
        [name, task, split, f'{meta["datasets"][key]["population"]:,}']
        for key, name, task, split in [
            ("ai2_arc", "ARC-Challenge", "Scientific reasoning", "Test"),
            ("hellaswag", "HellaSwag", "Commonsense reasoning", "Validation"),
            ("mmlu", "MMLU", "Multidisciplinary knowledge", "Test")]])
    grid = [r for r in medians
            if (r['model'], r['task'], r['study']) == ('q8', 'ai2_arc', 'long')]
    # Combined speedup uses one worker. GPU efficiency holds replicas per GPU fixed.
    single_gpu = {r['replicas_per_gpu']: float(r['median_wall_s']) for r in grid if r['gpus'] == '1'}
    panel = []
    for row in grid:
        g, r = row['gpus'], row['replicas_per_gpu']
        wall, evaluation = float(row['median_wall_s']), float(row['median_eval_s'])
        efficiency = 100 * single_gpu[r] / (int(g) * wall)
        values = [f'{wall:.2f}', f'{evaluation:.2f}', f'{single_gpu["1"] / wall:.2f}']
        if (g, r) == ('4', '4'):
            values = [r'\textbf{' + value + '}' for value in values]
        values[2] += r'$\times$'
        panel.append([g, r, *values, f'{efficiency:.1f}' + r'\%' if g != '1' else r'100\%'])
    rows('long_panel.tex', panel)
    models = {"q17":"Qwen3-1.7B", "q4":"Qwen3-4B", "q8":"Qwen3-8B",
              "l1":"Llama 3.2-1B", "l3":"Llama 3.2-3B", "l8":"Llama 3.1-8B"}
    tasks = {"ai2_arc":"ARC", "hellaswag":"HellaSwag", "mmlu":"MMLU"}
    timings = {(r["model"],r["task"],r["study"],int(r["gpus"]),int(r["replicas_per_gpu"])):
               float(r["median_wall_s"]) for r in medians}
    times, quality = [], []
    for study in ("bench","long"):
        for t,task in tasks.items():
            for m,model in models.items():
                if (m,t,study,1,1) not in timings:
                    continue
                seconds = [timings[m,t,study,g,r] for g in (1,2,4) for r in (1,2,4)]
                cells = [f"{x:.2f}" if x!=min(seconds) else r"\textbf{"+f"{x:.2f}"+"}" for x in seconds]
                times.append([model, task if study=="bench" else "ARC-L", *cells])
                if study=="long":
                    continue
                results = {(r["study"],r["format"]):r for r in reliability
                           if r["model"]==m and r["task"]==t and r["study"]!="W2"}
                row = [model, task]
                # Table III uses the matched panel baseline, including for Whole (BF16).
                for experiment, fmt in (("W1", "BF16"), ("W3", "BF16"),
                                        ("W3", "FP16"), ("W3", "RTN-W8")):
                    r = results[experiment, fmt]
                    acc,loss = float(r["accuracy"]),float(r["loss"])
                    row.extend([signed(100*(acc+loss)),signed(100*acc),signed(100*loss)])
                quality.append(row)
    rows("quality.tex", quality)
    rows("wall_grid.tex", times)
