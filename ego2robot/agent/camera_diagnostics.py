"""Camera-only sensitivity analysis. Suggestions are never applied automatically."""
import numpy as np
from scipy.optimize import least_squares


def projection_diagnostic(world):
    camera, cal = world['camera_pose'],world['calibration']
    K = np.array(cal['K'])
    xy = np.array(cal['pixels'])
    points = np.array(cal['landmarks'])
    origin = np.array(camera['pos'],float)
    target = np.array(camera['target'],float)
    fov = camera['fovy']

    def errors(delta):
        eye = origin+delta[:3]
        z = target+delta[3:6]-eye
        z /= max(np.linalg.norm(z),1e-8)
        x = np.cross(z,[0,0,1])
        x = x/np.linalg.norm(x) if np.linalg.norm(x)>1e-8 else np.array([1.,0.,0.])
        xyz = (points-eye)@np.array([x,np.cross(z,x),z]).T
        focal = K[1,2]/np.tan(np.deg2rad(fov+delta[-1])/2)
        return focal*xyz[:,:2]/np.maximum(.01,xyz[:,2:])+K[:2,2]-xy,xyz[:,2]

    residual,depth = errors(np.zeros(7))
    info = dict(pixel_residuals_predicted_minus_measured=residual,depth_m=depth,
                landmark_order=[p.get('name',str(i)) for i,p in enumerate(camera['landmarks'])])
    if len(points)<4 or np.linalg.matrix_rank(points-points.mean(axis=0))<2:
        return info
    # Penalize camera changes to reduce drift on poorly constrained planar scenes.
    def objective(d):
        uv,dist = errors(d)
        return np.r_[uv.ravel(),np.minimum(0,dist-.05)*1e3,d[:6]*100,d[6]]
    radius = [.24]*6
    fit = least_squares(objective,np.zeros(7),max_nfev=120,loss='soft_l1',f_scale=15,
                       bounds=([-v for v in radius]+[max(15-fov,-20)],radius+[min(120-fov,20)]))
    d = fit.x
    if fit.success and np.all(errors(d)[1]>.04):
        info['bounded_camera_suggestion'] = dict(cam_pos_m=(origin+d[:3]).round(6),
                cam_target_m=(target+d[3:6]).round(6), fovy_deg=round(fov+d[6],5))
    return info
