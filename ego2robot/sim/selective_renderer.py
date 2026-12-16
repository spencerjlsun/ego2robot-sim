"""Headless selective reconstruction. Image arrays are uint8 RGB throughout."""
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
import json
import warnings
from functools import lru_cache
import numpy as np
import mujoco as mj
import cv2
import trimesh
import imageio_ffmpeg


def stabilize(frames,masks=None,*,reject_drift=False):
    """Register frames to frame 0. Optional nonzero masks mark people and replaced objects."""
    frames = np.asarray(frames)
    h,w = frames.shape[1:3]
    if masks is None:
        masks = []
        for frame in frames:
            skin = cv2.inRange(cv2.cvtColor(frame,cv2.COLOR_RGB2YCrCb),(28,135,78),(255,178,130))
            count,labels,stats,_ = cv2.connectedComponentsWithStats(skin)
            large = np.where(stats[:,4]>.002*h*w)[0]
            masks.append(np.isin(labels,large[large!=0]).astype(np.uint8))
    if len(masks)!=len(frames):
        raise ValueError('provide one foreground mask per image')
    orb = cv2.ORB_create(nfeatures=2500)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)
    warped,invalid,transforms = [],[],[]
    for i,(frame,mask) in enumerate(zip(frames,masks)):
        mask = cv2.dilate((np.asarray(mask)>0).astype(np.uint8),np.ones((9,9),np.uint8))
        gray = cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
        kp,desc = orb.detectAndCompute(gray,1-mask)
        H = np.eye(3)
        registered = i==0
        if i==0:
            ref,ref_desc = kp,desc
            reference = gray
            corners = cv2.goodFeaturesToTrack(gray,600,.003,10,mask=1-mask)
        elif desc is not None and ref_desc is not None:
            pairs = sorted(matcher.match(desc,ref_desc),key=lambda x:x.distance)[:350]
            if len(pairs)>=8:
                a,b = np.float32([(kp[p.queryIdx].pt,ref[p.trainIdx].pt) for p in pairs]).transpose(1,0,2)
                candidate,inliers = cv2.findHomography(a,b,cv2.RANSAC,3.)
                if candidate is not None and inliers.sum()>=8 and .35<np.linalg.det(candidate[:2,:2])<3:
                    H = candidate
                    registered = True
        # Sparse texturing often defeats ORB. Track corners directly against the
        # reference and reject tracks that fail the backward consistency check.
        if i and corners is not None and len(corners)>=6:
            xy,status,_ = cv2.calcOpticalFlowPyrLK(reference,gray,corners,None)
            back,reverse,_ = cv2.calcOpticalFlowPyrLK(gray,reference,xy,None)
            good = (status & reverse).ravel().astype(bool)
            good &= np.linalg.norm((corners-back)[:,0],axis=1)<1.5
            x,y = np.rint(xy[:,0]).astype(int).T
            good &= mask[y.clip(0,h-1),x.clip(0,w-1)]==0
            if good.sum()>=6:
                fit,inliers = cv2.findHomography(xy[good],corners[good],cv2.RANSAC,3.)
                if fit is not None and inliers.sum()>=6 and .5<np.linalg.det(fit[:2,:2])<2:
                    H = fit
                    registered = True
        aligned = cv2.warpPerspective(frame,H,(w,h),borderMode=cv2.BORDER_REPLICATE)
        in_fov = cv2.warpPerspective(np.ones((h,w),np.uint8),H,(w,h),
                                     flags=cv2.INTER_NEAREST,borderValue=0)
        bad = cv2.warpPerspective(mask,H,(w,h),flags=cv2.INTER_NEAREST,borderValue=1)
        bad = np.maximum(bad,(in_fov==0).astype(np.uint8))
        if reject_drift and i:
            common = (bad==0)&(invalid[0]==0)
            # Never borrow from a new viewpoint on a failed registration.
            grid = np.float32([[[0,0],[w,0],[w,h],[0,h]]])
            shift = np.abs((cv2.perspectiveTransform(grid,H)-grid)/[w,h]).max()
            diff = cv2.absdiff(reference,cv2.cvtColor(aligned,cv2.COLOR_RGB2GRAY))
            if (not registered or shift>.24 or common.mean()<.12 or
                    np.median(diff[common])>17 or np.mean(diff[common]>35)>.25):
                bad[:] = 1
        warped.append(aligned)
        invalid.append(bad)
        transforms.append(H)
    return np.array(warped),np.array(invalid),np.array(transforms)


def background_plate(frames,masks=None):
    """Use a temporal window of nearby frames. Inpaint only holes never observed."""
    aligned,bad,H = stabilize(frames,masks)
    return _median(aligned,bad),H


def _median(aligned,bad):
    values = aligned.astype(np.float32)
    values[bad!=0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        median = np.nanmedian(values,axis=0)
    holes = np.isnan(median[...,0]).astype(np.uint8)
    if holes.all():
        raise ValueError('no unmasked background pixels')
    rgb = np.nan_to_num(median).astype(np.uint8)
    # Continue strong tabletop seams through large holes before local inpainting.
    # A narrow strip of known boundary colors keeps the two surfaces separate.
    _,labels,stats,_ = cv2.connectedComponentsWithStats(holes)
    for label,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<400 or y<3 or y+h+3>=len(rgb):
            continue
        x0,x1 = max(0,x-32),min(x+w+32,rgb.shape[1])
        profiles = np.stack([rgb[y-3:y,x0:x1],rgb[y+h:y+h+3,x0:x1]]).mean(axis=1)
        edge = np.diff(profiles.mean(axis=2),n=1,axis=1)
        peaks = np.abs(edge).argmax(axis=1)
        if np.prod(edge[np.arange(2),peaks])<600:
            continue
        for j,t in enumerate(np.linspace(0,1,h)):
            mid = int(round((1-t)*peaks[0]+t*peaks[1]))
            for k in range(-12,14):
                col = x0+mid+k
                if 0<=col<rgb.shape[1] and labels[y+j,col]==label:
                    sample = profiles[np.arange(2),(peaks+k).clip(0,x1-x0-1)]
                    rgb[y+j,col] = (1-t)*sample[0]+t*sample[1]
                    holes[y+j,col] = 0
    return cv2.inpaint(rgb,holes,4,cv2.INPAINT_NS)


@lru_cache(maxsize=1)
def _raster():
    src = Path(__file__).with_name('raster.cpp').resolve()
    with tempfile.TemporaryDirectory(dir=src.parent) as tmp:
        lib = Path(tmp)/'raster.so'
        subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(src),'-o',str(lib)],
                       check=True,cwd=tmp)
        fn = ct.CDLL(str(lib)).draw
        fn.argtypes = [ct.c_int,ct.c_int,ct.c_double]+[ct.c_void_p]*5+[ct.c_int]*2+[ct.c_void_p]*8+[ct.c_double]
        fn.restype = None
        return fn


def _geometry(m,i):
    typ = m.geom_type[i]
    size = m.geom_size[i]
    G = mj.mjtGeom
    if typ==G.mjGEOM_MESH:
        j = m.geom_dataid[i]
        v,n,f = m.mesh_vertadr[j],m.mesh_normaladr[j],m.mesh_faceadr[j]
        sl = slice(f,f+m.mesh_facenum[j])
        return m.mesh_vert[v:],m.mesh_face[sl],m.mesh_normal[n:],m.mesh_facenormal[sl]
    if typ==G.mjGEOM_BOX:
        obj = trimesh.creation.box(extents=2*size)
    elif typ==G.mjGEOM_CYLINDER:
        obj = trimesh.creation.cylinder(radius=size[0],height=2*size[1],sections=56)
    elif typ==G.mjGEOM_CAPSULE:
        obj = trimesh.creation.capsule(radius=size[0],height=2*size[1])
    elif typ==G.mjGEOM_SPHERE:
        obj = trimesh.creation.icosphere(radius=size[0])
    else:
        raise ValueError(f'unsupported geom type {typ}')
    if typ in (G.mjGEOM_BOX,G.mjGEOM_CYLINDER):
        normals,ni = obj.face_normals,np.repeat(np.arange(len(obj.faces))[:,None],3,axis=1)
    else:
        normals,ni = obj.vertex_normals,obj.faces
    return tuple(np.ascontiguousarray(a,dtype=t) for a,t in zip(
        (obj.vertices,obj.faces,normals,ni),(np.float32,np.int32,np.float32,np.int32)))


class SelectiveRenderer:
    def __init__(self,scene,width=640,height=480,aa=2):
        self.scene,self.width,self.height,self.aa = scene,width,height,aa
        m = scene.model
        self.draw = _raster()
        self.items = []
        for i in range(m.ngeom):
            if m.geom_group[i]==3:
                continue
            mat = m.geom_matid[i]
            color = (m.geom_rgba[i] if mat<0 else m.mat_rgba[mat]).astype(float)
            arrays = _geometry(m,i)
            self.items.append((i,color,arrays))

    def render(self,d,mode='wide',plate=None,source=None,background_depth=None,*,mask_only=False):
        if mode=='comparison':
            if source is None:
                raise ValueError('comparison requires a source frame')
            return np.hstack([cv2.resize(source,(self.width,self.height)),
                              self.render(d,'ego',plate,background_depth=background_depth)])
        if mode not in ('wide','ego'):
            raise ValueError(mode)
        m = self.scene.model
        w,h = self.width*self.aa,self.height*self.aa
        mj.mj_forward(m,d)
        cam = d.camera(mode)
        eye = cam.xpos
        view = np.ascontiguousarray(cam.xmat.reshape(3,3).T*[ [1],[-1],[-1] ])
        f = h*.5/np.tan(np.deg2rad(m.cam_fovy[cam.id])*.5)
        depth = np.full((h,w),np.inf,np.float32)
        mask = np.zeros((h,w),np.uint8)
        shadow = np.zeros_like(mask)
        rgb = np.empty((h,w,3),np.uint8)
        rgb[:] = np.linspace([178,198,212],[232,235,232],h)[:,None]
        plane = 0. if self.scene.spec.mobile else self.scene.world['table_z']
        for i,color,arrays in self.items:
            group = int(m.geom_group[i])
            self.draw(w,h,f,depth.ctypes.data,None if mask_only else rgb.ctypes.data,mask.ctypes.data,shadow.ctypes.data,
                      color.ctypes.data,group,len(arrays[1]),*(a.ctypes.data for a in arrays),
                      d.geom_xmat[i].ctypes.data,d.geom_xpos[i].ctypes.data,view.ctypes.data,eye.ctypes.data,plane)
        if mask_only:
            return mask!=0
        if mode=='ego' and plate is not None:
            bg = cv2.resize(plate,(w,h))
            if background_depth is not None:
                mask[depth>cv2.resize(background_depth,(w,h))] = 0
            rgb[mask==0] = bg[mask==0]
        shade = cv2.GaussianBlur(shadow,(0,0),max(1,w/140))
        shade[mask!=0] = 0
        rgb = (rgb*(1-shade[...,None].astype(np.float32)*(.28/255))).astype(np.uint8)
        return cv2.resize(rgb,(self.width,self.height),interpolation=cv2.INTER_AREA)


def export(scene,trace,frames,output,masks=None,width=640,height=480,fps=25,window=21):
    """One real frame per trace sample. For a static scene use the full clip as window."""
    if len(trace)!=len(frames) or not trace or window<1:
        raise ValueError('require nonempty, time-aligned frame and trace sequences')
    if width%2 or height%2:
        raise ValueError('H.264 dimensions must be even')
    folder = Path(output)
    folder.mkdir(exist_ok=True,parents=True)
    rnd = SelectiveRenderer(scene,width,height)
    big = SelectiveRenderer(scene,width*2,height*2)
    aligned,bad,H = stabilize(frames,masks)
    writers,trajectory = {},[]
    try:
        for mode,name in zip(('ego','wide','comparison'),('robot_reconstructed','wide','comparison')):
            writer = imageio_ffmpeg.write_frames(str(folder/(name+'.mp4')),
                    (width*2 if mode=='comparison' else width,height),fps=fps,codec='libx264',
                    quality=9,macro_block_size=1,ffmpeg_log_level='error')
            writer.send(None)
            writers[mode] = writer
        for i,(time,q) in enumerate(trace):
            if i%window==0:
                sl = slice(max(0,i-window//2),min(len(trace),i+window+window//2))
                plate = _median(aligned[sl],bad[sl])
            d = scene.data(q)
            source = aligned[i]
            ego = rnd.render(d,'ego',plate)
            writers['ego'].send(ego)
            writers['wide'].send(rnd.render(d))
            writers['comparison'].send(np.hstack([cv2.resize(source,(width,height)),ego]))
            if i in (0,len(trace)//2,len(trace)-1):
                for mode in ('ego','wide'):
                    img = big.render(d,mode,plate)
                    if not cv2.imwrite(str(folder/f'{mode}_{i:05}.png'),img[:,:,::-1]):
                        raise IOError('keyframe write failed')
            trajectory.append(dict(time_s=time,sites={k:dict(position_m=d.site(k).xpos.tolist(),
                    rotation=d.site(k).xmat.reshape(3,3).tolist()) for k in scene.sites}))
    finally:
        for writer in writers.values():
            writer.close()
    (folder/'eef_trajectory.json').write_text(json.dumps(trajectory,indent=2)+'\n')
