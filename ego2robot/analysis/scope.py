"""Tabulate the visible action alongside the simulated predicate without relabeling either."""
import csv,json
from pathlib import Path
from collections import defaultdict
R=Path(__file__).resolve().parents[1]/'results'
def write(name,rows):
 with (R/(name+'.csv')).open('w',newline='')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 by=defaultdict(list)
 rows=[]
 for row in csv.DictReader((R/'paired.csv').open()):
  k=row['episode_id']; mode=json.loads((R/'inference/max'/(k+'.json')).read_text())['observation']['mode']
  r=json.loads((R/'exp1_episodes'/k/'result.json').read_text());predicate=r['predicate']
  rows.append(dict(**row,video_action=mode,dynamics_test=predicate,robot=r['embodiment']))
  by[mode,predicate].append(row)
 assert len(rows)==135
 write('action_to_test',rows)
 write('action_groups',[dict(video_action=a,dynamics_test=b,clips=len(g),terminal=sum(int(p['physics_post'])for p in g),strict=sum(int(p['strict_post'])for p in g)) for (a,b),g in sorted(by.items())])
if __name__=='__main__':main()
