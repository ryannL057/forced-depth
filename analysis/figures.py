"""Draw Figure 1 and Supplementary Figure S1 from the reproduced estimates."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
from matplotlib.transforms import ScaledTranslation
import numpy as np

from .data import TRAINING_DEPTH


TEXT_WIDTH_PT = 449.59
HEIGHT_MM = 46
# title, x-limits, x ticks, y-limits, y ticks. The two CTM panels share the full
# 0-100 range. Each Ouro panel has its own narrower range, because its curves
# occupy a small part of 0-100 and the Ouro-2.6B gap of 12 points is otherwise
# hard to see; both carry their own tick labels.
PANELS = {
    'CTM matched': ('CTM mazes', (20, 950), [25, 75, 200, 400, 800], (-3, 112), [0, 50, 100]),
    'Parity': ('Parity CTM', (45, 950), [75, 150, 400, 800], (-3, 112), [0, 50, 100]),
    'Ouro-1.4B': ('Ouro-1.4B', (.9, 36), [1, 2, 4, 8, 16, 32], (33, 99), [40, 60, 80]),
    'Ouro-2.6B': ('Ouro-2.6B', (.9, 36), [1, 2, 4, 8, 16, 32], (49, 97), [50, 70, 90]),
}
LEFT, RIGHT, BOTTOM, TOP = .066, .994, .215, .715
GAPS = [.016, .048, .048]           # between panels A-B, B-C, C-D (figure fraction)
STYLE = {             # colour, line width, line style, label
    'base': ('#7a7a7a', 1.0, (0, (3, 2)), 'Unmodified'),
    'early': ('#bd5b2b', 1.6, '-', 'Early supervision'),
    'late': ('#2877ac', 1.6, '-', 'Late supervision'),
}

COLUMN_WIDTH_PT = 213.41
CONTRAST_HEIGHT_MM = 52
GROUPS = {'CTM matched': 'Mazes', 'Parity': 'Parity', 'Ouro-1.4B': 'Ouro-1.4B', 'Ouro-2.6B': 'Ouro-2.6B'}
ROWS = [('early', 'base', r'early $-$ unmod.'), ('late', 'base', r'late $-$ unmod.'),
        ('late', 'early', r'late $-$ early')]
MEASURES = {          # offset within the row, colour, marker, face
    'forced': (+.19, '#222222', 'D', 'white', 'Forced-depth accuracy'),
    'policy': (-.19, '#1b7837', 'o', '#1b7837', 'Policy accuracy'),
}
LINTHRESH = .01

PLOT_STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "legend.frameon": False, "xtick.major.width": .6, "ytick.major.width": .6,
}


@plt.rc_context(PLOT_STYLE)
def plot_depths(curves, numbers, folder):
    curves, numbers = curves["families"], numbers["families"]
    fig = plt.figure(figsize=(TEXT_WIDTH_PT / 72.27, HEIGHT_MM / 25.4))
    width = (RIGHT - LEFT - sum(GAPS)) / 4
    lefts = [LEFT + i * width + sum(GAPS[:i]) for i in range(4)]
    axes = [fig.add_axes([x, BOTTOM, width, TOP - BOTTOM]) for x in lefts]
    for index, (ax, (name, (title, xlim, ticks, ylim, yticks))) in enumerate(zip(axes, PANELS.items())):
        fam, T = curves[name], curves[name]['forced_depth']
        mean = {}
        for arm, (color, lw, ls, _) in STYLE.items():
            acc = 100 * np.array(fam['arms'][arm]['accuracy_by_depth_per_seed'])
            depth = np.arange(1, acc.shape[1] + 1)
            mean[arm] = acc.mean(axis=0)
            if len(acc) > 1:
                ax.fill_between(depth, acc.min(axis=0), acc.max(axis=0), color=color, alpha=.20, lw=0, zorder=2)
            ax.plot(depth, mean[arm], color=color, lw=lw, ls=ls, zorder=3 if arm == 'base' else 4)
        training_depth = TRAINING_DEPTH[name]
        ax.axvline(training_depth, color='#c2c2c2', lw=.6, ls='--', zorder=1)
        ax.text(training_depth, .085, 'train', transform=ax.get_xaxis_transform(), ha='center', va='center',
                fontsize=6.5, color='#666666', bbox=dict(fc='white', ec='none', pad=.6), zorder=6)
        # the forced depth, and the gain that forced-depth accuracy reports there
        ax.axvline(T, color='#9a9a9a', lw=.6, ls=(0, (1, 2)), zorder=1)
        ax.annotate('', xy=(T, mean['late'][T - 1]), xytext=(T, mean['early'][T - 1]), zorder=7,
                    arrowprops=dict(arrowstyle='<|-|>', color='#222222', lw=.8, shrinkA=0, shrinkB=0,
                                    mutation_scale=6))
        ax.text(T, .955, '$T$', transform=ax.get_xaxis_transform(), ha='center', va='center',
                fontsize=8, color='#333333', bbox=dict(fc='white', ec='none', pad=.6), zorder=8)
        if index == 0:      # name the arrow once, where there is room for it
            ax.text(T * 1.16, (mean['late'][T - 1] + mean['early'][T - 1]) / 2, 'gain at $T$',
                    rotation=90, ha='left', va='center', fontsize=7.5, color='#222222')
        # where each model's fixed policy reads, and what it scores; dodge
        # colliding dots in points so overlapping arms/seeds remain readable
        y_span = ylim[1] - ylim[0]
        dots = [
            (arm, STYLE[arm][0], p['executed_depth'], 100 * p['accuracy'])
            for arm in STYLE for p in fam['arms'][arm]['policy']
        ]
        # cluster dots that share an executed depth and sit close in y
        by_depth = {}
        for idx, dot in enumerate(dots):
            by_depth.setdefault(dot[2], []).append(idx)
        dx_pts = [0.0] * len(dots)
        for idxs in by_depth.values():
            idxs.sort(key=lambda i: (dots[i][3], list(STYLE).index(dots[i][0])))
            clusters = []
            for i in idxs:
                if clusters and dots[i][3] - dots[clusters[-1][-1]][3] <= 0.055 * y_span:
                    clusters[-1].append(i)
                else:
                    clusters.append([i])
            for cl in clusters:
                if len(cl) == 1:
                    continue
                arms_in_cl = [arm for arm in STYLE if any(dots[i][0] == arm for i in cl)]
                if len(arms_in_cl) > 1:
                    # place distinct arms left-to-right; spread same-arm seeds slightly
                    arm_step = 2.6 if len(arms_in_cl) == 3 else 2.2
                    arm_center = {
                        a: (k - (len(arms_in_cl) - 1) / 2) * arm_step
                        for k, a in enumerate(arms_in_cl)
                    }
                    for a in arms_in_cl:
                        same = [i for i in cl if dots[i][0] == a]
                        for k, i in enumerate(same):
                            sub = (k - (len(same) - 1) / 2) * 0.85 if len(same) > 1 else 0.0
                            dx_pts[i] = arm_center[a] + sub
                else:
                    step = 1.8 if len(cl) == 2 else 1.5
                    for k, i in enumerate(cl):
                        dx_pts[i] = (k - (len(cl) - 1) / 2) * step
        for (arm, color, x, y), dx in zip(dots, dx_pts):
            trans = ax.transData + ScaledTranslation(dx / 72.0, 0.0, fig.dpi_scale_trans)
            ax.plot(x, y, ls='none', marker='o', ms=3.7,
                    mfc=color, mec='#111111', mew=.45, transform=trans, zorder=9)
        ax.set_xscale('log')
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.tick_params(labelsize=7.5, pad=2, length=2.5, labelleft=index != 1)
        ax.grid(axis='y', color='#e6e6e6', lw=.5, zorder=0)
        if index == 0:
            ax.set_ylabel(r'Held-out accuracy (%)', labelpad=2, fontsize=8)
        c = numbers[name]['contrasts']
        gap = 100 * c['forced_late_minus_early']['estimate']
        pol = 100 * c['policy_late_minus_early']['estimate']

        def label(text, dx, dy, **kw):
            ax.annotate(text, xy=(0, 1), xycoords='axes fraction', xytext=(dx, dy),
                        textcoords='offset points', ha='left', va='baseline', annotation_clip=False, **kw)
        label(rf'$\mathbf{{{chr(65 + index)}}}$  {title}', 0, 14.5, fontsize=9, color='#111111')
        label(rf'forced ${gap:+.1f}$, policy ${pol:+.1f}$', 0, 4.5, fontsize=8, color='#333333')
    fig.legend(handles=[Line2D([], [], color=c, lw=lw, ls=ls, label=text) for c, lw, ls, text in STYLE.values()] + [
        Line2D([], [], color='none', marker='o', ms=3.7, mfc='#bbbbbb', mec='#111111', mew=.45,
               label='Selected policy (one dot per training seed)')],
        loc='upper center', bbox_to_anchor=(.53, 1.035), ncol=4, fontsize=8,
        handlelength=1.9, columnspacing=1.6, handletextpad=.5)
    fig.text(.531, .012, 'Depth: read depth for curves, executed depth for policy dots (log scale)', ha='center', fontsize=8)
    for suffix in ['pdf', 'png']:
        fig.savefig(folder / ('figure-1.' + suffix), dpi=300, facecolor='white')
    plt.close(fig)


def excludes_zero(interval):
    return interval[0] > 0 or interval[1] < 0


@plt.rc_context(PLOT_STYLE)
def plot_contrasts(numbers, folder):
    numbers = numbers["families"]
    fig = plt.figure(figsize=(COLUMN_WIDTH_PT / 72.27, CONTRAST_HEIGHT_MM / 25.4))
    ax = fig.add_axes([.43, .175, .555, .73])
    ax.spines['left'].set_visible(False)
    y, yticks, ylabels, reversals, groups = 0.0, [], [], 0, []
    for family, group in GROUPS.items():
        top = y
        for a, b, text in ROWS:
            c = {m: numbers[family]['contrasts'][f'{m}_{a}_minus_{b}'] for m in MEASURES}
            opposite = c['forced']['estimate'] * c['policy']['estimate'] < 0
            if opposite and all(excludes_zero(c[m]['ci95_frozen_run']) for m in MEASURES):
                assert all(excludes_zero(c[m]['bonferroni24']) for m in MEASURES)
                ax.axhspan(y - .5, y + .5, color='#e9e9e9', lw=0, zorder=0)
                reversals += 1
            for m, (dy, color, marker, face, _) in MEASURES.items():
                ax.plot(c[m]['bonferroni24'], [y + dy] * 2, color=color, lw=.6, zorder=3)
                ax.plot(c[m]['ci95_frozen_run'], [y + dy] * 2, color=color, lw=2.0,
                        solid_capstyle='butt', zorder=4)
                ax.plot(c[m]['estimate'], y + dy, ls='none', marker=marker, ms=3.3, mfc=face,
                        mec=color, mew=.8, zorder=5)
            yticks.append(y)
            ylabels.append(text)
            y -= 1
        groups.append((group, (top + y + 1) / 2))
        y -= .45
    assert reversals == 5
    ax.axvline(0, color='#555555', lw=.6, zorder=2)
    ax.set_xscale('symlog', linthresh=LINTHRESH, linscale=.9)
    ax.set_xlim(-.75, 1.5)
    ax.set_xticks([-.1, -.01, 0, .01, .1, 1], [r'$-.1$', r'$-.01$', r'$0$', r'$+.01$', r'$+.1$', r'$+1$'])
    minor = [s * k * d for s in (-1, 1) for d in (.01, .1) for k in range(2, 10)] + [-.005, .005]
    ax.xaxis.set_minor_locator(FixedLocator([v for v in minor if -.75 < v < 1.5]))
    ax.tick_params(axis='x', which='minor', length=1.5, width=.4)
    ax.tick_params(axis='x', labelsize=7.5, pad=2, length=2.5)
    ax.set_yticks(yticks, ylabels, fontsize=7.5)
    ax.tick_params(axis='y', length=0, pad=3)
    ax.set_ylim(y + .9, .7)
    for group, centre in groups:
        fig.text(.008, ax.transData.transform((0, centre))[1] / fig.bbox.height, group,
                 ha='left', va='center', fontsize=8)
    fig.text(.5, .012, r'Accuracy difference (log scale beyond $\pm.01$)', ha='center', fontsize=8)
    fig.legend(handles=[Line2D([], [], color=color, lw=2.0, marker=marker, ms=3.3, mfc=face, mec=color,
                               mew=.8, label=text) for _, color, marker, face, text in MEASURES.values()],
               loc='upper center', bbox_to_anchor=(.56, 1.015), ncol=2, fontsize=8,
               handlelength=2.2, columnspacing=1.4, handletextpad=.5)
    for suffix in ['pdf', 'png']:
        fig.savefig(folder / ('figure-s1.' + suffix), dpi=300, facecolor='white')
    plt.close(fig)
