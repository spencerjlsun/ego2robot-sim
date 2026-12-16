"""Check mask-only rasterization against the shaded renderer, including hidden links."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from run_exp1_scale import *
from sim.selective_renderer import SelectiveRenderer
from sim.embodiments import compose_scene
from agent.rendering import dimensions,mobile_view
class ShadedMask:
    def __init__(self,func):self.func=func
    def __call__(self,*arg):
        a=list(arg)
        a[4]=self.rgb.ctypes.data
        return self.func(*a)
def one(e):
    p=EPISODES/e
    robot=read(p/'result.json')['embodiment'];s=compose_scene(robot,read(p/'world_spec.json'))
    w,h=dimensions(read(p/'motion.json'));rnd=SelectiveRenderer(s,w,h,aa=1)
    cam=s.model.cam_pos.copy()
    shaded=ShadedMask(rnd.draw);shaded.rgb=np.zeros((h,w,3),np.uint8)
    q=np.load(p/'trace.npz')['qpos']
    for i in [0,len(q)//2,-1]:
        if s.spec.mobile:mobile_view(s,q[i],cam)
        d=s.data(q[i])
        rnd.draw=shaded.func;mask=rnd.render(d,'ego',mask_only=True)
        rnd.draw=shaded;ref=rnd.render(d,'ego',mask_only=True)
        if not np.array_equal(mask,ref):raise ValueError((e,i))
    a=read(p/'plate_pixels.json');m=read(p/'result.json')
    assert len(a['observed'])==len(q)
    assert sum(a['observed'])/(len(q)*w*h)==m['background_preservation_ratio']
    return len(q)
if __name__=='__main__':
    start=time.monotonic()
    with ProcessPoolExecutor(1)as pool:
        z=list(pool.map(one,[r['episode_id']for r in manifest()]))
    dump(RESULTS/'mask_audit.json',dict(episodes=len(z),counted_frames=sum(z),rgb_mask_comparisons=3*len(z),exact=True,wall_s=time.monotonic()-start))
