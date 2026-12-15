"""Shared paths, palette, audited-data loaders and layout QA for the v7 paper figures.

Read the published tables and compact figure inputs from this repository.
"""
from pathlib import Path
import csv
import json
import itertools

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
RES = PAPER / 'tables'
CHECKS = PAPER / 'checks'
SHOW = STILLS = HERE / 'inputs'
EXAMPLE = json.loads((SHOW / 'frames.json').read_text())

INK, NAVY, TEAL, ORANGE, SLATE, CARD = '#0F172A', '#1E40AF', '#0F766E', '#C2410C', '#64748B', '#F8FAFC'
GRID, MID, WHITE = '#E2E8F0', '#94A3B8', '#FFFFFF'
PNAVY, PTEAL, PORANGE, PSLATE = '#EFF6FF', '#F0FDFA', '#FFF7ED', '#F1F5F9'

EMB = {'panda': 'Panda', 'iiwa': 'KUKA iiwa14', 'ur5e': 'UR5e + 2F-85', 'dual_panda': 'Dual Panda',
       'dexterous_allegro': 'Panda + Allegro', 'mobile_panda': 'Ridgeback + Panda',
       'mobile_bimanual': 'Ridgeback + Dual Panda', 'precision_panda': 'Precision Panda'}
FAM = {'tabletop_rigid': 'Tabletop rigid', 'articulated': 'Articulated', 'bimanual': 'Bimanual',
       'dexterous': 'Dexterous', 'mobile_nav_manip': 'Mobile nav + manip',
       'mobile_bimanual': 'Mobile bimanual', 'precision': 'Precision', 'internet_wild': 'Internet / wild'}
FAM_ORDER = ['tabletop_rigid', 'articulated', 'bimanual', 'dexterous', 'mobile_nav_manip',
             'mobile_bimanual', 'precision', 'internet_wild']

plt.rcParams.update({
    'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 7, 'pdf.fonttype': 42,
    'axes.linewidth': .6, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK, 'ytick.color': INK, 'xtick.labelsize': 6.3, 'ytick.labelsize': 6.3,
    'xtick.major.width': .5, 'ytick.major.width': .5, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelsize': 6.8,
    'axes.titlesize': 7.4, 'legend.frameon': False, 'legend.fontsize': 6.1, 'lines.linewidth': 1.1,
    'axes.titlepad': 3.0, 'axes.labelpad': 2.0, 'hatch.linewidth': .5})


def rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(Path(path).read_text())


def num(x):
    return float('nan') if x in ('', None) else float(x)


def truth(x):
    return str(x) == 'True'


def exp1_physics():
    """Initial and final MuJoCo predicate (no critic checks) per Exp 1 episode."""
    return {r['episode_id']: (bool(int(r['initial_physics'])), bool(int(r['final_physics'])))
            for r in rows(CHECKS/'episode_metrics.csv')}


def picture(path, aspect=None, crop=None, px=520):
    """Load an image, optionally crop (fractions l,t,r,b) and centre-crop to an aspect (w/h)."""
    im = (path if isinstance(path, Image.Image) else Image.open(path)).convert('RGB')
    if crop:
        W, H = im.size
        im = im.crop((int(crop[0]*W), int(crop[1]*H), int(crop[2]*W), int(crop[3]*H)))
    if aspect:
        W, H = im.size
        if W/H > aspect:
            w = int(H*aspect); im = im.crop(((W-w)//2, 0, (W-w)//2+w, H))
        else:
            h = int(W/aspect); im = im.crop((0, (H-h)//2, W, (H-h)//2+h))
    W, H = im.size
    if W > px:
        im = im.resize((px, int(round(H*px/W))), Image.LANCZOS)
    return np.asarray(im)


def video_frame(episode, index, aspect=None, px=520):
    return picture(SHOW/f'{episode}__human_{int(index)}.webp', aspect=aspect, px=px)

EDGE, SECONDARY = '#CBD5E1', '#475569'
plt.rcParams.update({
    'figure.dpi': 180, 'figure.facecolor': WHITE, 'axes.facecolor': WHITE,
    'axes.edgecolor': EDGE, 'axes.axisbelow': True, 'axes.labelcolor': SECONDARY,
    'xtick.color': SECONDARY, 'ytick.color': SECONDARY, 'xtick.major.size': 0,
    'ytick.major.size': 0, 'grid.linestyle': (0, (3, 2)), 'grid.color': GRID,
    'grid.linewidth': .55, 'text.parse_math': False,
    'lines.solid_capstyle': 'round', 'image.composite_image': False})


def photo(source, aspect, crop=None, gamma=.86):
    """Consistent midtone lift for print without moving the black or white points."""
    if isinstance(source, np.ndarray):
        source = Image.fromarray(source)
    rgb = picture(source, aspect, crop, px=760)
    return np.rint(255*(np.arange(256)/255)**gamma).astype('uint8')[rgb]


def plot_at(fig, x, y, w, h):
    W, H = fig.get_size_inches()
    return fig.add_axes([x/W, (H-y-h)/H, w/W, h/H])


def heading(fig, x, letter, title, size=8):
    W, H = fig.get_size_inches()
    fig.text(x/W, 1-.036/H, f'({letter})', color=NAVY, fontsize=size,
             weight='bold', va='top')
    fig.text((x+.21)/W, 1-.036/H, title, fontsize=size, weight='bold', va='top')
