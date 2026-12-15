"""Motion-guided sampling in clip coordinates, independent of the model."""
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

PHASES = ['initial_rest', 'pre_contact_approach', 'peak_interaction_1',
          'peak_interaction_2_or_reset', 'completion_release']


def read_frames(path, indices):
    video = cv2.VideoCapture(str(path))
    requested = set(indices)
    frames = {}
    try:
        for i in range(max(requested)+1):
            if not video.grab():
                raise IOError(f'missing frame {i}')
            if i in requested:
                ok, frame = video.retrieve()
                if not ok:
                    raise IOError('frame decode failed')
                frames[i] = frame
    finally:
        video.release()
    return [frames[i] for i in indices]


def motion(previous, gray, skin, grid):
    flow = cv2.calcOpticalFlowFarneback(previous, gray, None, .5, 3, 15, 3, 5, 1.2, 0)
    src = grid[4::8, 4::8].reshape(-1, 2)
    dst = src + flow[4::8, 4::8].reshape(-1, 2)
    bg = skin[4::8, 4::8].ravel() == 0
    if bg.sum() < 16:
        bg[:] = True
    H, inliers = cv2.findHomography(src[bg], dst[bg], cv2.RANSAC, 1.8)
    if H is None or inliers.sum() < 12 or not .65 < np.linalg.det(H[:2,:2]) < 1.5:
        camera = np.median(dst-src, axis=0)
    else:
        camera = cv2.perspectiveTransform(grid, H)-grid
    residual = np.linalg.norm(flow-camera, axis=-1)
    hand = np.sqrt(np.mean(np.square(residual)*(skin>0)))
    return [np.mean(np.linalg.norm(flow, axis=-1)), np.mean(residual), hand,
            np.mean(np.sum(np.square(camera), axis=-1)), np.mean(residual[skin==0]**2)
            if np.any(skin==0) else np.mean(residual**2)]


def select(scores, fps):
    n = len(scores)
    if n < 5:
        raise ValueError('at least five frames required')
    if n < 15:
        return np.linspace(0,n-1,5).astype(int).tolist()
    energy = gaussian_filter1d(scores[:,1]+1.35*scores[:,2], max(.6, fps*.075))
    # Maximize summed interaction energy with temporal separation, then seek
    # an onset and low-motion boundaries on either side.
    margin, gap = max(3,n//8), max(2,n//5)
    a,b = max(((a, a+gap+int(energy[a+gap:n-margin].argmax()))
               for a in range(margin,min(n//3+1,n-margin-gap))), key=lambda p: sum(energy[list(p)]))
    pre = max(1, a - max(1,round(fps*.55)))
    first = int(energy[1:max(2,min(pre,n//9))].argmin()+1) if pre>1 else 0
    tail = max(b+1, n-n//8)
    return [first,pre,a,b,tail+int(energy[tail:].argmin())]


def distill(path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or fps <= 0:
        raise IOError(path)
    scores = []
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            h,w = frame.shape[:2]
            ratio = min(1.,256/max(w,h))
            tile = cv2.resize(frame,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
            skin = cv2.inRange(cv2.cvtColor(tile,cv2.COLOR_BGR2YCrCb),(28,135,78),(255,178,130))
            if not scores:
                grid = np.indices(gray.shape,dtype=np.float32)[::-1].transpose(1,2,0).copy()
                scores.append([0]*5)
            else:
                scores.append(motion(previous,gray,skin,grid))
            previous = gray
    finally:
        video.release()
    scores = np.asarray(scores)
    indices = select(scores, fps)
    tiles = []
    scale = min(1.,480/max(w,h))
    for i,frame in enumerate(read_frames(path, indices)):
        tile = cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile,(0,0),(33,23),(22,22,22),-1)
        cv2.putText(tile,f'[{i}]',(4,16),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1,cv2.LINE_AA)
        tiles.append(tile)
    if not cv2.imwrite(str(out/'strip.jpg'), np.hstack(tiles),[cv2.IMWRITE_JPEG_QUALITY,90]):
        raise IOError('strip')
    np.save(out/'motion.npy',scores)
    return dict(total_frames=len(scores), fps=fps, duration_s=len(scores)/fps,
                resolution=[w,h], jitter_px_rms=float(np.sqrt(scores[1:,3].mean())/ratio),
                homography_residual_px_rms=float(np.sqrt(scores[1:,4].mean())/ratio),
                peak_motion_frames=indices[2:4], distilled_frame_indices=indices,
                phase_hints=PHASES)
