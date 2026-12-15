"""Reconstruction smoke test on a local HoyerChou clip. This is a manually aligned transfer."""
from pathlib import Path
import cv2
import numpy as np
from embodiments import compose_scene
from kinematics import solve_ik, min_jerk
from physics_verifier import verify
from selective_renderer import export

HERE = Path(__file__).resolve().parent
CLIP = HERE.parent/'corpus/clips/hoyer_pick-00156.mp4'


def run():
    source = cv2.VideoCapture(str(CLIP))
    if not source.isOpened():
        raise FileNotFoundError(CLIP)
    start = np.array([.49,0,.024])
    end = np.array([.61,-.04,.124])
    scene = compose_scene('panda',dict(task_family='lift',hz=600,
        objects=[dict(name='sponge',type='box',pos=start,size=(.027,.048,.024),
                      rgba=(.93,.76,.14,1),mass=.04)],
        camera_pose=dict(pos=(.66,.68,.85),target=(.685,0,.07),fovy=43),target=end,tolerance=.02))
    R = np.array([[0,1,0],[1,0,0],[0,0,-1.]])
    q = solve_ik(scene,start,R)
    assert q.success
    plan = [dict(positions=start,rotations=R,jaw=.075)]*14
    plan += [dict(positions=start,rotations=R,jaw=.01)]*13
    plan += [dict(positions=p,rotations=R,jaw=.01)
             for p in min_jerk(start,end,np.linspace(0,1,30))]
    trace = []
    result = verify(scene,plan,initial_q=q.qpos,period=1/30,settle=.5,trace=trace)
    print(result,flush=True)
    frames,masks = [],[]
    for i in range(len(trace)):
        ok,frame = source.read()
        assert ok
        frames.append(frame[:,:,::-1])
        # Conservative clip-specific ROIs for the replaced sponge and both forearms.
        mask = np.zeros(frame.shape[:2],np.uint8)
        mask[225:377,535:670] = 1
        if i>=16:
            mask[150:,110:860] = 1
        masks.append(mask)
    source.release()
    out = HERE/'qa/reconstruction'
    export(scene,trace,frames,out,masks,width=960,height=540,fps=30,window=len(trace))
    for name in ('robot_reconstructed','wide','comparison'):
        cap = cv2.VideoCapture(str(out/(name+'.mp4')))
        count = 0
        while True:
            ok,img = cap.read()
            if not ok:
                break
            assert img.shape[:2]==(540,1920 if name=='comparison' else 960)
            count += 1
        assert count==len(trace)
        cap.release()
        print(name,count)


if __name__=='__main__':
    run()
