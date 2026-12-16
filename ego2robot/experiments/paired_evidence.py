"""Tie paired registrations to this run's selected image, prompt and request IDs."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def load(path):
    return json.loads(path.read_text())

def physics_hashes():
    paths=['agent/scene_compiler.py','agent/registration.py','sim/embodiments.py',
           'sim/kinematics.py','sim/physics_verifier.py']
    return {k:sha((ROOT/k).read_bytes()) for k in paths}

def evidence(eid,effort,*,spec=None,call_ids=None):
    path=RESULTS/'inference'/effort/(eid+'.json')
    data=load(path)
    assert data['episode_id']==eid and data['effort']==effort
    if spec is None:
        spec=load(RESULTS/'exp1_episodes'/eid/'SelectiveWorldSpec.json')
    assert spec['episode_id']==eid and spec['signature']==data['signature']
    assert spec['observation']==data['observation']
    if call_ids is not None:
        assert set(data['call_ids']) <= set(call_ids)
    folder = ROOT/'inputs'/'frames'/eid
    m=load(folder/'motion.json')
    assert m['image_sha256']==data['image_sha256']==sha((folder/'contact.jpg').read_bytes())
    assert data['source_sha256']==m['source_sha256']
    assert data['request']['frame_indices']==m['image_indices']
    prompt=(ROOT/'agent'/'system_prompt.txt').read_text()
    signature=sha((prompt+json.dumps(data['request'],sort_keys=True)+data['image_sha256']+effort).encode())
    assert signature==data['signature']
    return dict(image_sha256=data['image_sha256'],source_sha256=data['source_sha256'],
                signature=signature,inference_sha256=sha(path.read_bytes()),call_ids=data['call_ids'])

def verify():
    assert load(RESULTS/'exp2_runtime.json')['physics_sha256']==physics_hashes()
    assert load(RESULTS/'exp4_runtime.json')['checked_physics_sha256']==physics_hashes()
    selected=load(ROOT/'inputs'/'matched.json')
    native=load(ROOT/'inputs'/'exp2_native_ids.json')
    with (ROOT/'corpus'/'manifest.csv').open(newline='') as f:
        rows={r['episode_id']:r for r in csv.DictReader(f)}
    with (ROOT/'ledger'/'costs.csv').open(newline='') as f:
        ledger={r['call_id']:r for r in csv.DictReader(f)}
    refs={}
    def accept(eid,effort,entry):
        item=evidence(eid,effort,spec=entry.get('spec'),call_ids=entry['call_ids'])
        assert item['source_sha256']==rows[eid]['sha256']==entry['source_sha256']
        calls=[ledger[k] for k in item['call_ids']]
        assert all(c['episode_id']==eid and c['requested_effort']==effort and c['embodiment']==rows[eid]['primary_embodiment'] for c in calls)
        assert any(c['parsed'].lower()=='true' and c['response_effort']==effort for c in calls)
        refs.setdefault(eid,{})[effort]=item
    for eid in sorted(set(selected['exp2']+selected['exp4']+native)):
        accept(eid,'max',load(RESULTS/'exp1_episodes'/eid/'result.json'))
    for entry in load(ROOT/'inputs'/'exp4_inputs.json')['interpretations']:
        accept(entry['episode_id'],entry['effort'],entry)
    matched=[d for d in refs.values() if len(d)==3]
    assert len(matched)==30
    for d in matched:
        assert len({item['image_sha256'] for item in d.values()})==1
        assert len({item['signature'] for item in d.values()})==3
    reviews={}
    for eid in native:
        plan=load(RESULTS/'native'/'episodes'/eid/'scene_plan.json')
        if not plan.get('review_ids'):
            continue
        raw=load(RESULTS/'inference'/'review'/(eid+'.json'))
        assert plan['review_ids']==raw['call_ids']
        assert raw['main_signature']==refs[eid]['max']['signature']==plan['source_signature']
        calls=[ledger[cid] for cid in raw['call_ids']]
        assert all(c['episode_id']==eid and c['stage']=='review' for c in calls)
        assert any(c['parsed'].lower()=='true' and c['response_effort']=='max' for c in calls)
        folder=ROOT/'inputs'/'frames'/eid
        assert [sha((folder/name).read_bytes()) for name in ('ref.jpg','held.jpg')]==raw['image_sha256']
        held=raw['request']['test_frames']
        assert len(set(held))==len(held)==6
        assert not set(held).intersection(load(folder/'motion.json')['image_indices'])
        reviews[eid]=dict(images=raw['image_sha256'],call_ids=raw['call_ids'])
    result=dict(matched_images=len(matched),episodes=len(refs),registrations=sum(map(len,refs.values())),
                native_reviews=len(reviews))
    (RESULTS/'exp24_evidence.json').write_text(json.dumps(dict(**result,inputs=refs,reviews=reviews),indent=2)+'\n')
    return result

if __name__=='__main__':
    print(verify())
