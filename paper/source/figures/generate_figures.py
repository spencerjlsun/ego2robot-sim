"""Build all six vector figures of the Ego2Robot v7 paper from audited CSV/JSON outputs.

Usage (from the project root):
    python paper/source/figures/generate_figures.py [fig1 fig2 ...]

Each figure is written as figures/generated/figN_*.pdf. After drawing, every text artist is checked for
collisions, clipping at the figure border and overflow of its card; any defect aborts the run.
"""
import sys
import os
sys.dont_write_bytecode = True
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import HERE                      # noqa: E402
from layout import audit                     # noqa: E402
import importlib                             # noqa: E402

FIGS = {
    'fig1': ('fig1_teaser', 'fig_teaser'),
    'fig2': ('fig2_architecture', 'fig_arch'),
    'fig3': ('fig3_cross_embodiment', 'fig_cross'),
    'fig4': ('fig4_physics_traces', 'fig_traces'),
    'fig5': ('fig5_cost_ablation', 'fig_cost'),
    'fig6': ('fig6_policy_robustness', 'fig_policy'),
}


def main(names):
    failures = 0
    for key in names or FIGS:
        name, module = FIGS[key]
        out = importlib.import_module(module).build()
        fig, containers = (out.fig, out.containers) if hasattr(out, 'fig') else (out, [])
        issues = audit(fig, containers)
        meta = {'Title': name, 'Author': 'Jianli Sun', 'Creator': 'generate_figures.py (matplotlib)'}
        if not issues:
            dest = HERE / 'generated' / f'{name}.pdf'
            dest.parent.mkdir(exist_ok=True)
            tmp = dest.with_suffix('.pdf.tmp')
            try:
                fig.savefig(tmp, format='pdf', metadata=meta, dpi=360)
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
        from matplotlib import pyplot as plt
        plt.close(fig)
        print(f'{name}.pdf  {fig.get_size_inches()[0]:.2f} x {fig.get_size_inches()[1]:.2f} in  '
              f'text defects: {len(issues)}')
        for i in issues:
            print('   ', i)
        failures += len(issues)
    return failures


if __name__ == '__main__':
    sys.exit(1 if main(sys.argv[1:]) else 0)
