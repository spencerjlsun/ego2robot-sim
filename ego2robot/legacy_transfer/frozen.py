# Jianli Sun | Institute of Automation, Chinese Academy of Science
"""Gate and adaptation rules fixed BEFORE reading the two external analyses.
Only the source clock and two turn durations can change, never the poses or physical thresholds.
"""
import re,math
from numbers import Integral
def assess(data,nframes,fps):
    reasons=[]
    if data.get('cap_detached_observed') is not True:reasons.append('detachment_not_observed')
    if data.get('stabilizing_hand')!='left':reasons.append('stabilizing_hand_not_left')
    if data.get('turning_hand')!='right':reasons.append('turning_hand_not_right')
    if data.get('clear_direction')!='right':reasons.append('right_clearance_unconfirmed')
    roles=data.get('roles',{})
    if not re.search('瓶|bottle',str(roles.get('left','')),re.I):reasons.append('bottle_role_unverified')
    if not re.search('盖|cap|lid',str(roles.get('right','')),re.I):reasons.append('cap_role_unverified')
    c,t,d=[data.get(k) for k in ('contact_start_frame','first_twist_frame','detached_frame')]
    phases=data.get('phases') or []
    real=lambda x:isinstance(x,Integral) and not isinstance(x,bool)
    valid_clock=all(real(j) for j in (c,t,d)) and 0<=c<=t<d<nframes and fps>0
    if not valid_clock:reasons.append('missing_or_invalid_anchors')
    spans=[z for z in phases if real(z.get('start_frame')) and real(z.get('end_frame')) and
           0<=z['start_frame']<=z['end_frame']<nframes]
    if not spans or len(spans)!=len(phases) or any(z['start_frame']<=x['end_frame'] for x,z in zip(spans,spans[1:])):
        reasons.append('invalid_phase_sequence')
    at=[z for z in spans if valid_clock and z['start_frame']<=d<=z['end_frame']]
    confidence=at[0].get('confidence') if len(at)==1 else None
    if not isinstance(confidence,(float,int)) or not .9<confidence<=1:
        reasons.append('detachment_phase_confidence_not_above_0.90')
    return dict(eligible=not reasons,decision='simulate_once' if not reasons else 'manual_review_no_replay',
        reasons=reasons,detachment_phase_confidence=confidence,
        contact_start_frame=c,first_twist_frame=t,detached_frame=d,nframes=nframes,fps=fps)
def adapt(original,gate):
    """Preserve all original poses. Each turn spans 45% of observed twist-to-clear seconds
    at the original robot 30 Hz, with the previously validated 78-frame floor per turn.
    Fixed reset, jaws, lift and transport remain as specified in 10_bimanual.
    """
    if not gate['eligible']:raise ValueError('review required')
    c,t,d,n,fps=(gate[k] for k in ('contact_start_frame','first_twist_frame','detached_frame','nframes','fps'))
    span=d-t
    turns=max(78,round(.45*span*30/fps))
    start=max(0,c-round(.4*fps));end=min(n-1,d+round(.6*fps))
    src={'ready':start,'approach':round((start+c)/2),'stabilize':c,'grasp':t,
         'turn_1':t+round(span*.42),'open':t+round(span*.46),'reset':t+round(span*.56),
         'regrasp':t+round(span*.60),'turn_2':d,'lift':d+round((end-d)*.35),
         'clear_right':d+round((end-d)*.85),'hold':end}
    key=[];prev=0;i=0
    for k,label,_,pose in original.key:
        i+=turns if label in ('turn_1','turn_2') else k-prev
        key.append((i,label,src[label],pose.copy()));prev=k
    original.key=key
    return original
