"""Recompute stock-geometry checks and timing from a completed native export.

Usage from the study root:
    python native/run_contact_audit.py

Run each selected clip in a fresh Python process. Readback timing sums the
individual analysis intervals. Process startup and summary audit are separate.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
from time import time
from contact_readback import OUT,CASES,read,write,is_dual,is_tool,delivered
import dual_checks,tool_contacts,tray,contact_summary

def one(k):
    plan=read(OUT/'episodes'/k/'scene_plan.json')
    if not is_dual(k) and not is_tool(k,plan):return {}
    r={};t=time()
    x=delivered(k)
    if is_dual(k):
        r['dual']=dual_checks.stats(x)
        if tray.is_tray(k,plan):r['tray']=tray.check(x)
    else:r['tool']=tool_contacts.check(x)
    r['time']=dict(id=k,started_unix=t,wall_s=time()-t,input_sha256=x.input_sha256)
    return r

def aggregate(results):
    def group(key):
        return [results[k][key] for k in CASES if k in results and key in results[k]]
    entries=group('time')
    runtime=dict(wall_s=sum(x['wall_s'] for x in entries),
                 scope='Cumulative one-worker readback time, excluding idle time and superseded renders.',
                 tokens=0,api_usd=0,entries=entries)
    return dict(dual_checks=dual_checks.report(group('dual')),tool_contacts=group('tool'),
                tray_contacts=tray.report(group('tray')),contact_runtime=runtime)

def run():
    results={}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'case.json'
        for k in CASES:
            g=read(OUT/'episodes'/k/'scene_plan.json')
            if not (is_dual(k) or is_tool(k,g)):continue
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--case',k,'--output',str(path)],check=True)
            results[k]=read(path)
            print(k,round(results[k]['time']['wall_s'],3),flush=True)
    for name,data in aggregate(results).items():write(OUT/(name+'.json'),data)
    contact_summary.main()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=CASES.keys(),help=argparse.SUPPRESS)
    p.add_argument('--output',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.case:
        if args.output is None:p.error('--case needs --output')
        write(args.output,one(args.case))
    else:run()

