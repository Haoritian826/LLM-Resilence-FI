"""Regenerate the paper's vector figures from the supplied evidence."""

from pathlib import Path

import matplotlib

matplotlib.use('pdf')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

FIGURES = Path(__file__).resolve().parents[1] / 'generated/Figures'
COLORS = ('#205888', '#a74617', '#15735b')
FORMATS = {'BF16': 'BF16', 'FP16': 'FP16', 'RTN-W8': 'INT8'}
MODELS = {'q17': 'Qwen3-1.7B', 'q4': 'Qwen3-4B', 'q8': 'Qwen3-8B',
          'l1': 'Llama 3.2-1B', 'l3': 'Llama 3.2-3B', 'l8': 'Llama 3.1-8B'}
TASKS = {'ai2_arc': 'ARC-Challenge', 'hellaswag': 'HellaSwag', 'mmlu': 'MMLU'}


def save(fig, name):
    fig.savefig(FIGURES / f'{name}.pdf', metadata={'CreationDate': None})
    plt.close(fig)


def losses(rows):
    """Convert the stored fractions and question-bootstrap limits to pp."""
    loss, lo, hi = np.array([[float(r[k]) for k in ('loss', 'lo', 'hi')]
                             for r in rows]).T * 100
    return loss, (loss - lo, hi - loss)


def style_axis(ax, grid='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color='#d9e1e7', lw=.55)
    ax.tick_params(length=0, pad=2, labelsize=7)
    ax.spines[['left', 'bottom']].set_color('#a6b6c1')
    ax.spines[['left', 'bottom']].set_linewidth(.55)


def plot_whole_model(reliability):
    data = {(r['model'], r['task']): r for r in reliability if r['study'] == 'W1'}
    fig, ax = plt.subplots(figsize=(3.43, 1.72))
    fig.subplots_adjust(left=.125, right=.992, bottom=.205, top=.84)
    x = np.arange(len(MODELS))
    for j, (task, label, color) in enumerate(zip(TASKS, ('ARC', 'HellaSwag', 'MMLU'),
                                                 ('#21577f', '#388a87', '#e1ab55'))):
        y, err = losses([data[m, task] for m in MODELS])
        ax.bar(x + (j-1)*.265, y, .245, color=color, label=label, yerr=err,
               error_kw=dict(ecolor='#243745', elinewidth=.6, capsize=1.25, capthick=.6))
    style_axis(ax)
    labels = [name.replace(' ', '\n') if name.startswith('Llama') else name.replace('-', '\n')
              for name in MODELS.values()]
    ax.set(xticks=x, xticklabels=labels, xlim=(-.52, 5.52), ylim=(0, 5.7),
           yticks=range(6), ylabel='Accuracy loss (pp)')
    ax.tick_params(axis='x', labelsize=6.7, pad=3)
    ax.legend(ncols=3, bbox_to_anchor=(.5, 1.01), loc='lower center', frameon=False,
              fontsize=7.4, handlelength=1.3, columnspacing=1.3, handletextpad=.45,
              borderaxespad=0)
    save(fig, 'whole_model')


def plot_sensitivity(reliability):
    """Separate the three ARC sweeps. Only the bit panel uses a log scale."""
    data = {(r['model'], r['group']): r for r in reliability if r['study'] == 'W2'}
    fig = plt.figure(figsize=(3.43, 2.83))
    depth = fig.add_axes([.127, .63, .264, .236])
    module = fig.add_axes([.445, .63, .538, .236])
    bit = fig.add_axes([.127, .078, .856, .305])
    for ax in (depth, module, bit):
        style_axis(ax)
    for j, (model, marker, color) in enumerate(zip(('q8', 'l8'), ('o', 's'), COLORS)):
        for ax, groups in [(depth, ['depth0', 'depth1', 'depth2']),
                           (module, [f'{m}_proj' for m in ('q','k','v','o','gate','up','down')])]:
            y, err = losses([data[model, g] for g in groups])
            ax.errorbar(np.arange(len(y)) + (j-.5)*.31, y, yerr=err, fmt=marker,
                        ms=3.3, color=color, lw=.82, capsize=1.65, capthick=.75)
        y, _ = losses([data[model, f'bit{i}'] for i in range(16)])
        assert min(y) > 0
        bit.plot(np.arange(16) + (j-.5)*.36, y, marker=marker, ls='none',
                 ms=3.6, color=color, label=MODELS[model])
    for ax, title, labels in [(depth, '(a) Layer group', ['Early', 'Mid', 'Late']),
                              (module, '(b) Module', ['Q','K','V','O','Gate','Up','Down'])]:
        ax.set(ylim=(-.25, 8.35), yticks=[0, 2, 4, 6, 8], xticks=range(len(labels)),
               xticklabels=labels, xlim=(-.54, len(labels)-.46))
        ax.set_title(title, fontsize=7.9, pad=3)
        ax.tick_params(axis='x', labelsize=6.55, pad=3)
    module.tick_params(labelleft=False)
    depth.set_ylabel('Loss (pp)', fontsize=7.4, labelpad=2)
    bit.set(yscale='log', ylim=(.065, 128), xlim=(-.55, 15.55),
            xticks=range(16), yticks=[.1, 1, 10, 100], yticklabels=['0.1','1','10','100'])
    bit.minorticks_off()
    bit.set_ylabel('Loss (pp)', fontsize=7.4, labelpad=2)
    bit.axvspan(6.5, 14.5, color='#eaf1f7', lw=0, zorder=0)
    for j, model in enumerate(('q8', 'l8')):
        value = 100 * float(data[model, 'bit14']['loss'])
        x = 14 + (j - .5) * .36
        bit.annotate(f'{MODELS[model]}   {value:.2f} pp', xy=(x, value),
                     xytext=(11.3, (52, 16)[j]), ha='right', va='center',
                     fontsize=7.35, color=COLORS[j],
                     arrowprops=dict(arrowstyle='-', lw=.73, relpos=(1,.5), color=COLORS[j],
                                     shrinkA=1.5, shrinkB=2.7))
    bit.get_xticklabels()[14].set_fontweight('bold')
    for pos, field in [(3, 'Fraction'), (10.5, 'Exponent'), (15, 'Sign')]:
        bit.text(pos, 1.055, field, transform=bit.get_xaxis_transform(),
                 ha='center', fontsize=6.9, color='#3c5467')
    bit.set_title('(c) BF16 bit position', fontsize=7.9, pad=14)
    bit.tick_params(axis='x', pad=3)
    fig.legend(*bit.get_legend_handles_labels(), ncols=2, loc='upper center',
               fontsize=7.6, frameon=False, handlelength=1, handletextpad=.35,
               borderaxespad=.05)
    save(fig, 'bit_sensitivity')


def plot_format_comparison(reliability):
    """Compare all three formats to their own clean baselines on the two 8B models."""
    data = {(r['model'], r['task'], r['format']): r
            for r in reliability if r['study'] == 'W3'}
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(3.43, 1.78))
    fig.subplots_adjust(left=.133, right=.993, bottom=.123, top=.74, wspace=.085)
    x = np.arange(len(TASKS))
    for ax, model in zip(axes, ('q8', 'l8')):
        style_axis(ax)
        for j, (fmt, color) in enumerate(zip(FORMATS, COLORS)):
            values, _ = losses([data[model, task, fmt] for task in TASKS])
            ax.bar(x + (j - 1)*.26, values, width=.24, color=color, label=FORMATS[fmt])
        ax.axhline(0, lw=.65, color='#485966')
        ax.set(xticks=x, xticklabels=('ARC', 'HellaSwag', 'MMLU'), xlim=(-.52, 2.52),
               yticks=range(6), ylim=(-.45, 5.2))
        ax.tick_params(axis='x', labelsize=6.55, pad=3)
        ax.set_title(MODELS[model], fontsize=7.9, pad=4)
    axes[0].set_ylabel('Accuracy loss (pp)', fontsize=7.7, labelpad=3)
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=3, loc='upper center',
               frameon=False, fontsize=7.4, handlelength=1.3, handletextpad=.45,
               columnspacing=1.6, borderaxespad=.04)
    save(fig, 'format_comparison')


def plot_scaling(grid, timings):
    """Isolate each change before comparing the combined configurations."""
    runs = {(int(r['gpus']), int(r['replicas_per_gpu'])): r for r in grid
            if (r['model'], r['task'], r['study']) == ('q8', 'ai2_arc', 'long')}
    samples = {r: [] for r in (1, 2, 4)}
    for row in timings:
        if (row['model'], row['task'], row['study'], row['gpus']) == ('q8', 'ai2_arc', 'long', '1'):
            samples[int(row['replicas'])].append(float(row['steady_busy_pct']))
    assert all(len(values) == 5 for values in samples.values())

    def speed(g, r, metric='median_wall_s'):
        return float(runs[1, 1][metric]) / float(runs[g, r][metric])

    fig = plt.figure(figsize=(3.43, 2.35))
    a = fig.add_axes((.085, .624, .354, .283))
    b = fig.add_axes((.608, .624, .38, .283))
    c = fig.add_axes((.085, .08, .90, .304))
    for ax in (a, b, c):
        style_axis(ax)
    for ax, title in [(a, '(a) One replica per GPU'), (b, '(b) One GPU')]:
        ax.set_title(title, fontsize=7.6, pad=5)
        ax.set(ylim=(0, 4.3), yticks=[0, 1, 2, 3, 4])
    a.set_ylabel('Speedup', fontsize=7, labelpad=1)
    levels = [1, 2, 4]
    a.plot(levels, levels, '--', color='#637381', lw=.95)
    a.text(2.42, 3.4, 'Ideal', color='#475765', fontsize=6.7, ha='center')
    points = [speed(g, 1) for g in levels]
    a.plot(levels, points, '-o', ms=3.5, lw=1.3, color=COLORS[0])
    a.set(xticks=levels, xlim=(.8, 4.38))
    a.set_xlabel('GPUs', fontsize=7.2, labelpad=1)
    for g, y in zip(levels[1:], points[1:]):
        a.annotate(f'{y:.2f}', (g, y), xytext=(3, -9), textcoords='offset points',
                   ha='right' if g == 4 else 'left', color=COLORS[0], fontsize=6.7)

    bars = b.bar(range(3), [speed(1, r) for r in levels], .54, color=COLORS[0])
    b.bar_label(bars, fmt='%.2f', padding=1.3, fontsize=6.8)
    b.set(xticks=range(3), xticklabels=levels, xlim=(-.52, 2.52))
    b.text(-.095, -.16, 'Replicas', transform=b.transAxes, ha='right', fontsize=6.5)
    b.text(-.095, -.36, 'GPU busy', transform=b.transAxes, ha='right', fontsize=6.5)
    for j, r in enumerate(levels):
        b.text(j, -.36, f'{np.median(samples[r]):.1f}%', transform=b.get_xaxis_transform(),
               ha='center', fontsize=6.5)

    configs = [(1, 1), (1, 4), (4, 1), (4, 4)]
    x = np.arange(len(configs))
    for j, (key, label) in enumerate([('median_wall_s', 'End-to-end'),
                                      ('median_eval_s', 'Evaluation')]):
        bars = c.bar(x + (j-.5)*.40, [speed(g, r, key) for g, r in configs],
                     .36, color=COLORS[j], label=label)
        c.bar_label(bars, fmt='%.2f', padding=1, fontsize=6.7)
    c.set(ylim=(0, 13), yticks=[0, 4, 8, 12], xlim=(-.54, 3.54),
          xticks=x, xticklabels=[f'{g} × {r}' for g, r in configs])
    c.set_ylabel('Speedup', fontsize=7, labelpad=1)
    c.set_title('(c) GPUs × replicas per GPU', fontsize=7.6, pad=4)
    c.legend(loc='upper left', fontsize=6.8, ncols=2, frameon=False, borderaxespad=.12,
             handlelength=1.1, columnspacing=1, handletextpad=.4)
    save(fig, 'strong_scaling')


def plot_formats(reliability):
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(7, 2.1),
                             layout='constrained')
    for ax, (task, title) in zip(axes, TASKS.items()):
        for j, (fmt, color, marker) in enumerate(zip(FORMATS, COLORS, ('o', 's', '^'))):
            selected = {row['model']: row for row in reliability if row['task'] == task
                        and row['format'] == fmt and row['study'] == 'W3'}
            rows = [selected[model] for model in MODELS]
            loss, lo, hi = (np.array([100 * float(row[key]) for row in rows])
                            for key in ('loss', 'lo', 'hi'))
            ax.errorbar(loss, np.arange(len(rows)) + (j - 1) * .20,
                        xerr=(loss - lo, hi - loss), fmt=marker, ms=3.0, color=color,
                        capsize=1.6, lw=.85)
        ax.axvline(0, color='.45', ls=':', lw=.75)
        ax.set(title=title, xlabel='Accuracy loss (pp)', xlim=(-1, 6),
               yticks=range(len(MODELS)), yticklabels=MODELS.values())
    axes[0].invert_yaxis()
    handles = [Line2D([], [], color=c, marker=m, ls='none', label=FORMATS[f], ms=3.8)
               for c, m, f in zip(COLORS, ('o', 's', '^'), FORMATS)]
    axes[-1].legend(handles=handles, loc='lower right', frameon=False, fontsize=7)
    save(fig, 'format_losses')


def plot_layout():
    """Illustrate cyclic question assignment on two GPUs with two workers each."""
    from matplotlib.patches import Arc, FancyBboxPatch, Polygon, Rectangle

    fig = plt.figure(figsize=(247 / 72, 193 / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 247), ylim=(193, 0))
    ax.axis('off')
    ink, blue, line = '#183850', '#20577F', '#456D87'
    edge, light, weight, fault = '#90B4CB', '#E9F3FA', '#78A9C8', '#D6531B'
    mid = 123.5

    def text(x, y, s, size, color=ink, bold=False, align='center'):
        ax.text(x, y, s, ha=align, va='center', fontsize=size, color=color,
                weight='bold' if bold else 'normal')

    def box(x, top, w, h, fill, stroke=edge, radius=2):
        ax.add_patch(FancyBboxPatch((x-w/2, top), w, h, fc=fill, ec=stroke,
                     boxstyle=f'round,pad=0,rounding_size={radius}', lw=.65))

    def arrow(x, top, bottom):
        ax.annotate('', (x, bottom), (x, top), arrowprops=dict(
            arrowstyle='-|>', lw=.85, color=line, mutation_scale=8,
            shrinkA=0, shrinkB=0))

    def cycle(x, y):
        ax.add_patch(Arc((x, y), 8, 8, theta1=10, theta2=305, color=blue, lw=1))
        ax.add_patch(Polygon([(x+4.3, y-1), (x+.8, y-2.4), (x+3.7, y-4.6)],
                             color=blue, lw=0))

    def cell(x, y, damaged=False):
        ax.add_patch(Rectangle((x-2.35, y-2.35), 4.7, 4.7, lw=0,
                               fc=fault if damaged else weight))
        if damaged:
            ax.plot(x, y, marker='x', ms=3.1, mew=.8, color='white')

    # Q indices are positions in the shuffled question list.
    text(mid, 6, 'Evaluation questions', 8.6, bold=True)
    for a, b in [(1, 64), (183, 246)]:
        ax.plot([a, b], [6, 6], color=edge, lw=.65)
    box(mid, 14, 229, 17, '#F5F9FC')
    questions = [rf'$Q_{i}$' for i in range(8)] + [r'$\cdots$', r'$Q_{n-1}$']
    for i, label in enumerate(questions):
        x = 9 + 22*i
        if i:
            ax.plot([x, x], [14, 31], lw=.5, color='#B6CEDD')
        text(x + (11 if i < 9 else 15.5), 22.5, label, 8.4)

    text(mid, 42, 'Cyclic task distribution', 8, blue)
    ax.plot([mid, mid], [31, 36], color=line, lw=.85)
    faults = [(1, 1), (3, 2), (2, 0), (0, 2)]
    for gpu, center in enumerate((60, 187)):
        ax.plot([center, mid + (2*gpu-1)*49], [42, 42], color=line, lw=.85)
        arrow(center, 42, 53)
        box(center, 54, 118, 89, light, radius=4)
        text(center, 62.5, f'GPU {gpu}', 8.6, blue, bold=True)

        for replica, x in enumerate((center - 28, center + 28)):
            j = 2*gpu + replica
            box(x, 71, 52, 57, 'white', radius=2.5)
            text(x, 79, f'Worker {j}', 7.55, bold=True)
            text(x, 89.5, rf'$Q_{j},\,Q_{j+4},\,\ldots$', 8, blue)
            # One complete private replica, with a single corrupted weight.
            for offset in (4, 2, 0):
                box(x-8+offset, 100-offset, 29, 23.5, 'white', radius=.8)
            for col in range(5):
                for row in range(4):
                    cell(x-19+col*5.5, 103.5+row*5.5, (col, row) == faults[j])
            cycle(x+16, 110)
        text(center, 135, 'Private replicas', 7.5, blue)
        ax.plot([center, center], [143, 150], color=line, lw=.85)

    ax.plot([60, 187], [150, 150], color=line, lw=.85)
    arrow(mid, 150, 158)
    box(mid, 159, 105, 17, blue, blue, radius=3)
    text(mid, 167.5, 'Aggregate results', 8.1, 'white', bold=True)

    cell(7, 185.5)
    text(13, 185.5, 'Model weight', 7.2, align='left')
    cell(69, 185.5, True)
    text(75, 185.5, 'Corrupted weight', 7.2, align='left')
    cycle(151, 185.5)
    text(159, 185.5, 'Inject → Infer → Restore', 7.05, align='left')
    save(fig, 'layout')


def build(reliability, grid, timings):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    plot_layout()
    plot_whole_model(reliability)
    plot_sensitivity(reliability)
    plot_format_comparison(reliability)
    plot_scaling(grid, timings)
    plot_formats(reliability)
