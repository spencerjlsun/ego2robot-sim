"""Exact two-sided tests on matched registrations at clip and recording level."""
from collections import Counter
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'
NAMES=['medium','high','max','medium_router','high_router','full']

def tail(weights):
    """Distribution of a signed integer sum under all possible label exchanges."""
    ways=Counter({0:1})
    for weight in weights:
        if weight:
            prev=ways
            ways=Counter()
            for score,n in prev.items():
                ways[score+weight]+=n
                ways[score-weight]+=n
    obs=abs(sum(weights))
    count=sum(n for score,n in ways.items() if abs(score)>=obs)
    return count,sum(ways.values())

def compare(src,first,second,score):
    clips={k:int(r[score])-int(second[k][score]) for k,r in first.items()}
    sums=Counter({g:0 for g in src.values()})
    for eid,delta in clips.items():
        sums[src[eid]]+=delta
    wins=list(clips.values()).count(1)
    losses=list(clips.values()).count(-1)
    d=wins+losses
    # Conditional exact McNemar test, using a symmetric two-sided binomial tail.
    p=min(1.,2*sum(math.comb(d,i) for i in range(min(wins,losses)+1))/(2**d))
    clip_count,clip_total=tail(list(clips.values()))
    assert p==clip_count/clip_total
    count,total=tail(list(sums.values()))
    return dict(n=len(clips),wins=wins,losses=losses,ties=len(clips)-d,
        first_passed=sum(int(r[score]) for r in first.values()),
        second_passed=sum(int(r[score]) for r in second.values()),
        difference_pp=100*sum(clips.values())/len(clips),mcnemar_p=p,
        sources=len(sums),source_wins=sum(v>0 for v in sums.values()),
        source_losses=sum(v<0 for v in sums.values()),source_ties=sum(v==0 for v in sums.values()),
        source_signflip_p=count/total,extreme_signs=count,distinct_nonzero_signs=total,
        source_deltas=dict(sorted(sums.items())),
        discordant=[dict(episode_id=k,source=src[k],delta=delta) for k,delta in clips.items() if delta])

def build():
    path=RESULTS/'exp4_per_episode.csv'
    with path.open(newline='') as stream:rows=list(csv.DictReader(stream))
    with (ROOT/'corpus/manifest.csv').open(newline='') as stream:
        records={r['episode_id']:r for r in csv.DictReader(stream)}
    sources=json.loads((ROOT/'corpus/sources.json').read_text())
    # Canonical recording identity is the original file digest, before clipping.
    ids=json.loads((ROOT/'inputs/matched.json').read_text())['exp4']
    source={};canonical={};digests={}
    for eid in ids:
        choices=[(k,v['sha256']) for k,v in sources.items() if v['source_url']==records[eid]['source_url']]
        assert len(choices)==1,eid
        name,sha=choices[0]
        assert len(sha)==64
        key=canonical.setdefault(sha,name)
        source[eid]=key;digests[key]=sha
    summary=json.loads((RESULTS/'exp4_summary.json').read_text())
    labels=[r['variant'] for r in summary['variants']]
    assert len(rows)==180 and len(set(labels))==len(NAMES)==6
    data={}
    for name,label in zip(NAMES,labels,strict=True):
        group=[r for r in rows if r['variant']==label]
        assert [r['episode_id']for r in group]==ids
        data[name]={r['episode_id']:r for r in group}
    output=dict(episodes=len(ids),sources=len(canonical),source_digests=digests,
                variants=dict(zip(NAMES,labels)),rows_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                method='First named policy minus second. Exact two-sided McNemar on paired clips. '
                       'For source sign flips, sum clip differences by original video SHA-256, swap both policy labels '
                       'jointly within each recording, and enumerate the absolute total at least as extreme as observed. '
                       'Zero sums cancel, so their signs are omitted. Both tests give unadjusted exploratory p values.')
    for first,second in itertools.combinations(NAMES,2):
        key=first+'_vs_'+second
        output[key]={metric:compare(source,data[first],data[second],metric)
                     for metric in ('physics_success','strict_pass')}
    (RESULTS/'exp4_paired.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    return output

if __name__=='__main__':
    print(json.dumps(build()['medium_router_vs_full'],indent=2))
