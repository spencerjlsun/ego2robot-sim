"""Checks used for comparing control revisions."""
REPROJECTION_PX = 40.

def faults(metrics, threshold=REPROJECTION_PX):
    tests = {'task_success':not metrics['task_success'],
             'ik_success_rate':metrics['ik_success_rate']<.98,
             'self_collision_count':metrics['self_collision_count']>0,
             'workspace_violation_count':metrics['workspace_violation_count']>0,
             'peak_rim_load_N':metrics['peak_rim_load_N']>5.,
             'reprojection_err_px':(metrics['reprojection_err_px'] or 0)>threshold,
             'orientation':metrics.get('yaw_error_deg',0)>15 or metrics.get('tilt_deg',0)>10}
    return [name for name,failed in tests.items() if failed]


def rank(m,threshold):
    return (not m['task_success'],bool(m['self_collision_count']),len(faults(m,threshold)),
            -m['ik_success_rate'],m['peak_rim_load_N'],m['reprojection_err_px'] or 0.)


