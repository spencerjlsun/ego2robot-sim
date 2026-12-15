import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT/'pilot_outputs'
COHORT = [
    ('tabletop_rigid','panda','hoyer_pick-00156'),
    ('precision','precision_panda','humyn_terminal-00150'),
    ('dexterous','dexterous_allegro','hoyer_reorient-00180'),
    ('bimanual','dual_panda','hoyer_tray-00150'),
    ('mobile_bimanual','mobile_bimanual','humyn_36258d50-01260'),
]


def episodes():
    with (ROOT/'corpus/manifest.csv').open() as f:
        rows = {r['episode_id']:r for r in csv.DictReader(f)}
    for family, robot, eid in COHORT:
        row = rows[eid]
        if (row['task_family'], row['primary_embodiment']) != (family, robot):
            raise ValueError(eid)
        yield row,robot
