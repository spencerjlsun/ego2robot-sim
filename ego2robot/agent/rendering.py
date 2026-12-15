"""Bounded-memory RGB export with tracking cameras and foreground masks."""
from contextlib import ExitStack
from copy import copy

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.spatial.transform import Rotation
from .astra_client import dump
from .keyframe_distiller import read_frames
from . import scene_compiler  # initialize the local simulator imports
from sim.embodiments import BASE
from sim.selective_renderer import SelectiveRenderer, stabilize, _median

VIDEOS = ('robot_reconstructed','wide','comparison')


def mask(frame,boxes):
    h,w = frame.shape[:2]
    skin = cv2.inRange(cv2.cvtColor(frame,cv2.COLOR_RGB2YCrCb),(28,135,78),(255,178,130))
    _,labels,stats,_ = cv2.connectedComponentsWithStats(skin)
    # Exclude very large connected regions such as a wood table.
    ids = np.flatnonzero((stats[:,4]>.002*h*w)&(stats[:,4]<.24*h*w))
    out = np.isin(labels,ids[ids!=0]).astype(np.uint8)
    for box in boxes:
        x,y,x2,y2 = np.rint(np.multiply(box,[w,h,w,h])).astype(int)
        out[y:y2,x:x2] = 1
    if out.mean()>.95:
        raise ValueError('no reliable visible plate')
    return out


def audit(folder,count,width,height):
    for name in VIDEOS:
        video = cv2.VideoCapture(str(folder/(name+'.mp4')))
        expected = (height,width*(2 if name=='comparison' else 1),3)
        try:
            for _ in range(count):
                ok,frame = video.read()
                if not ok or frame.shape!=expected or frame[::16,::16].std()<3:
                    raise IOError(f'{name}: invalid frame')
            if video.read()[0]:
                raise IOError(f'{name}: extra frames')
        finally:
            video.release()
    for i in [0,count//2,count-1]:
        for mode in ('ego','wide'):
            img = cv2.imread(str(folder/f'{mode}_{i:05}.png'))
            if img is None or img.shape!=(2*height,2*width,3):
                raise IOError('PNG verification failed')


def ego_view(renderer,initial_q=None):
    # The overhead precision view can be inside the forearm. Cut away the
    # proximal visual meshes, retaining the wrist, hand, pins and complete wide view.
    scene = renderer.scene
    if not scene.spec.precision:
        if scene.embodiment_id!='iiwa' or initial_q is None:
            return renderer
        # A near-field iiwa link can fill the entire portrait image.
        # Detect on the initial pose, then use one consistent cutaway for
        # both plate accounting and all exported frames of this scene.
        probe = SelectiveRenderer(scene,160,160*renderer.height//renderer.width,aa=1)
        if probe.render(scene.data(initial_q),'ego',mask_only=True).mean()<.99:
            return renderer
    view = copy(renderer)
    proximal = {f'arm0_link{i}' for i in range(7)}
    view.items = [item for item in renderer.items
                  if scene.model.body(scene.model.geom_bodyid[item[0]]).name not in proximal]
    return view


def mobile_view(scene,q,camera0):
    # The reference tile may precede the carried segment. Place the virtual
    # robot camera above the chassis and point it along the moving tray axis.
    x,y,yaw = q[scene.indices(BASE)]
    origin = np.array([x,y,0.])
    heading = Rotation.from_euler('z',yaw)
    scene.model.cam_pos[:] = camera0+origin
    eye = np.array([.28,0,1.59])
    backward = eye-[.58,0,1.]
    backward /= np.linalg.norm(backward)
    right = np.array([0.,-1.,0.])
    mount = Rotation.from_matrix(np.column_stack((right,np.cross(backward,right),backward)))
    cam = scene.model.camera('ego').id
    scene.model.cam_pos[cam] = heading.apply(eye)+origin
    scene.model.cam_quat[cam] = np.roll((heading*mount).as_quat(),1)


def plate_for(clip,ref,meta,boxes,*,pixels=True,mobile=False):
    keys = np.asarray(meta['distilled_frame_indices'])
    total = meta['total_frames']
    # Always include the reference and near neighbours. Sample across the
    # entire clip at a fixed station. Moving cameras use a rolling window.
    span = round(meta['fps']*.75) if mobile else total
    lo,hi = max(0,ref-span),min(total-1,ref+span)
    indices = [ref,*range(max(0,ref-4),min(total,ref+5),2),
               *np.linspace(lo,hi,9,dtype=int),*(k for k in keys if lo<=k<=hi)]
    indices = list(dict.fromkeys(indices))
    frames = [cv2.cvtColor(f,cv2.COLOR_BGR2RGB) for f in read_frames(clip,indices)]
    masks = [mask(f,boxes[np.argmin(abs(keys-i))]) for f,i in zip(frames,indices)]
    aligned,bad,_ = stabilize(frames,masks,reject_drift=True)
    observed = np.any(bad==0,axis=0)
    if not observed.any():
        raise ValueError('no visible plate')
    plate = None
    if pixels:
        # Preserve observed reference pixels. Use temporal samples only in holes.
        valid = np.any(bad==0,axis=(1,2))
        plate = _median(aligned[valid],bad[valid])
        plate[bad[0]==0] = aligned[0][bad[0]==0]
    return plate,observed


def frame_indices(trace,spec):
    start = spec['event_graph'][0]['source_frame_range'][0]
    end = spec['event_graph'][-1]['source_frame_range'][1]
    return np.rint(np.interp([t for t,_ in trace],[0,trace[-1][0]],[start,end])).astype(int)


def dimensions(meta):
    w,h = meta['resolution']
    width = min(960,w)//2*2
    return width,round(width*h/w/2)*2


def preservation(scene,trace,clip,spec,meta):
    # Count only observed photographic samples remaining after z-buffer
    # compositing. Exclude inpainting, including seam continuation.
    width,height = dimensions(meta)
    rnd = ego_view(SelectiveRenderer(scene,width,height,aa=1),trace[0][1])
    idx = frame_indices(trace,spec)
    boxes = spec['selective_partition']['foreground_boxes']
    camera0,orientation0 = scene.model.cam_pos.copy(),scene.model.cam_quat.copy()
    counts = []
    try:
        for i,(_,q) in enumerate(trace):
            if i==0 or (scene.spec.mobile and i%15==0):
                ref = idx[i] if scene.spec.mobile else meta['distilled_frame_indices'][0]
                _,observed = plate_for(clip,ref,meta,boxes,pixels=False,mobile=scene.spec.mobile)
                real = cv2.resize(observed.astype(np.uint8),(width,height),interpolation=cv2.INTER_NEAREST)>0
            if scene.spec.mobile:
                mobile_view(scene,q,camera0)
            foreground = rnd.render(scene.data(q),'ego',mask_only=True)
            counts.append(int(np.count_nonzero(real & ~foreground)))
    finally:
        scene.model.cam_pos[:] = camera0
        scene.model.cam_quat[:] = orientation0
    return counts,width*height


def render(scene,trace,clip,spec,meta,out):
    width,height = dimensions(meta)
    rnd = SelectiveRenderer(scene,width,height,aa=1)
    big = SelectiveRenderer(scene,width*2,height*2,aa=2)
    ego_rnd,ego_big = ego_view(rnd,trace[0][1]),ego_view(big,trace[0][1])
    idx = frame_indices(trace,spec)
    boxes = spec['selective_partition']['foreground_boxes']
    camera0 = scene.model.cam_pos.copy()
    orientation0 = scene.model.cam_quat.copy()
    trajectory = []
    if not scene.spec.mobile:
        plate,_ = plate_for(clip,meta['distilled_frame_indices'][0],meta,boxes)
    with ExitStack() as cleanup:
        writers = []
        for name in VIDEOS:
            size = (width*2 if name=='comparison' else width,height)
            enc = imageio_ffmpeg.write_frames(str(out/(name+'.mp4')),size,fps=25,
                    codec='libx264',quality=9,macro_block_size=1,ffmpeg_log_level='error')
            enc.send(None)
            cleanup.callback(enc.close)
            writers.append(enc)
        try:
            for left in range(0,len(trace),15):
                source = read_frames(clip,idx[left:left+15])
                frames = [cv2.cvtColor(f,cv2.COLOR_BGR2RGB) for f in source]
                if scene.spec.mobile:
                    plate,_ = plate_for(clip,idx[left],meta,boxes,mobile=True)
                for j,frame in enumerate(frames):
                    i = left+j
                    t,q = trace[i]
                    if scene.spec.mobile:
                        mobile_view(scene,q,camera0)
                    d = scene.data(q)
                    ego = ego_rnd.render(d,'ego',plate)
                    wide = rnd.render(d,'wide')
                    for enc,img in zip(writers,[ego,wide,np.hstack([cv2.resize(frame,(width,height)),ego])]):
                        enc.send(img)
                    if i in (0,len(trace)//2,len(trace)-1):
                        for mode in ('ego','wide'):
                            img = (ego_big if mode=='ego' else big).render(d,mode,plate)
                            if not cv2.imwrite(str(out/f'{mode}_{i:05}.png'),img[:,:,::-1]):
                                raise IOError('PNG export failed')
                    trajectory.append(dict(time_s=t,source_frame=int(idx[i]),
                        sites={s:dict(position_m=d.site(s).xpos.copy(),
                                      rotation=d.site(s).xmat.reshape(3,3).copy()) for s in scene.sites}))
        finally:
            scene.model.cam_pos[:] = camera0
            scene.model.cam_quat[:] = orientation0
    dump(out/'eef_trajectory.json',trajectory)
    audit(out,len(trace),width,height)
    print("Media verified",meta['episode_id'],len(trace),"frames per view",flush=True)
