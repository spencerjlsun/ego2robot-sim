"""Figure 6: Exp 5 open-loop stress test (720 draws) and closed-loop BC rollouts (3,000)."""
import json

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from common import (INK, NAVY, TEAL, ORANGE, SLATE, MID, CARD, WHITE, EMB, RES,
                    rows, plot_at, heading, SECONDARY)

W, H = 9.0, 2.86
FAIL = {'transport_target_miss': ('Target miss', '#F4A261'),
        'obstacle_collision': ('Obstacle collision', '#64748B'),
        'contact_slip': ('Contact slip', '#94A3B8'),
        'rim_impact': ('Rim impact', ORANGE)}
REG = [('1x Direct-Mapped Human', '1× direct', '#CBD5E1'),
       ('1x Astra-Corrected', '1× Astra', '#60A5FA'),
       ('10x Astra Code-World Digital Cousins', '10× cousins', TEAL),
       ('25x Astra Code-World Digital Cousins', '25× cousins', NAVY)]
TASK = {'tabletop_rigid': 'Tabletop pick\n(Panda)',
        'articulated': 'Drawer\n(iiwa14)',
        'precision': 'Dual-pin insert\n(Precision Panda)',
        'dexterous': 'Cup reorient\n(Allegro)',
        'mobile_bimanual': 'Mobile tray\n(Ridgeback+Dual)'}


def panel_a(fig):
    R = rows(RES/'exp5_robustness.csv')
    ax = plot_at(fig, 1.38, .62, 2.52, 1.84)
    seen = set()
    for k, r in enumerate(R):
        n = int(r['draws'])
        p = float(r['pass_rate_pct'])
        ax.barh(k, p, .62, color=TEAL, zorder=2, label='Pass' if k == 0 else None)
        left = p
        for mode, cnt in json.loads(r['failure_modes']).items():
            w = 100*cnt/n
            lab, col = FAIL[mode]
            ax.barh(k, w, .62, left=left, color=col, zorder=2, label=None if mode in seen else lab)
            seen.add(mode)
            left += w
        if p >= 25:
            ax.text(p - 2.2, k, f'{p:.1f}%', va='center', ha='right',
                    fontsize=6.45, color=WHITE, fontweight='bold', zorder=4)
        else:
            ax.text(p + 3.2, k, f'{p:.1f}%', va='center', ha='left',
                    fontsize=6.45, color=TEAL, fontweight='bold', zorder=5,
                    bbox=dict(boxstyle='round,pad=0.16', fc=WHITE, ec=TEAL, lw=.55))
    ax.set_yticks(range(len(R)), [EMB[r['embodiment']] for r in R], fontsize=6.75, color=INK)
    ax.set_ylim(len(R)-.42, -.58)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ['0', '25', '50', '75', '100%'])
    ax.set_xlabel(f'Share of {R[0]["draws"]} perturbed draws per target', fontsize=7.05)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', zorder=0)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='lower left', bbox_to_anchor=(-.30, 1.02),
              ncol=3, fontsize=6.25, handlelength=.95, handletextpad=.35,
              columnspacing=.75, borderaxespad=0)


def panel_b(fig):
    P = rows(RES/'exp5_policy.csv')
    d = {(r['task_family'], r['regime']): r for r in P}
    tasks = list(dict.fromkeys(r['task_family'] for r in P))
    ax = plot_at(fig, 4.55, .62, 4.38, 1.84)
    for k in range(len(tasks)):
        if k % 2 == 0:
            ax.axvspan(k - .48, k + .48, color=CARD, zorder=0)
    bw = .195
    for j, (key, lab, col) in enumerate(REG):
        for k, t in enumerate(tasks):
            r = d[(t, key)]
            m = 100*float(r['mean_success_rate'])
            s = 100*float(r['std_across_seeds'])
            x = k + (j - 1.5)*bw
            bar_h = max(m, 0.8 if m == 0 else m)
            ax.bar(x, m if m > 0 else 0, bw*.88, color=col, zorder=2, label=lab if k == 0 else None)
            if s > 0:
                ax.errorbar(x, m, yerr=[[min(s, m)], [s]], fmt='none', ecolor=INK,
                            elinewidth=.75, capsize=1.6, capthick=.7, zorder=3)
            if m > 0:
                top_y = m + (s if s > 0 else 0) + 1.8
                txt = '100' if m >= 99.95 else f'{m:.1f}'
                ax.text(x, top_y, txt, ha='center', va='bottom', fontsize=5.8,
                        fontweight='bold', color=INK, zorder=4)
            elif j == 0 or t == 'dexterous':
                ax.text(x, 1.5, '0', ha='center', va='bottom', fontsize=5.3,
                        color=SLATE, zorder=4)
    ax.set_xticks(range(len(tasks)), [TASK[t] for t in tasks], fontsize=6.6, color=INK)
    ax.set_xlim(-.52, len(tasks) - .48)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100], ['0', '25', '50', '75', '100%'])
    ax.set_ylabel('Closed-loop success (%)', fontsize=7.05)
    ax.grid(axis='y', zorder=0)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=4, fontsize=6.6,
              handlelength=1.0, handletextpad=.4, columnspacing=1.1, borderaxespad=0)


def build():
    P = rows(RES/'exp5_policy.csv')
    n_rollouts = sum(int(r['rollouts']) for r in P)
    n_models = len(P) * 3
    fig = plt.figure(figsize=(W, H))
    heading(fig, .02, 'a', 'Open-loop perturbation stress test  (720 draws)', 8.5)
    heading(fig, 4.18, 'b', f'Closed-loop BC rollouts  ({n_models} models, {n_rollouts:,} rollouts)', 8.5)
    panel_a(fig)
    panel_b(fig)
    return fig
