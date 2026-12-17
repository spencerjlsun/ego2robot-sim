"""Reviewed tripod plans for the two arm installations."""


def settings(i, robot):
    ii = robot == "iiwa"
    return {
        "flip": int(i > 2 or ii),
        "yaw": (60 if i == 4 else -60) if ii else -35,
        "dist": 0.625 if ii and i == 3 else 0.57,
        "release": 0.025 if i == 0 else 0,
        "shift": 0.03 if i == 4 else 0,
        "K": 8,
        "F": 1.2,
        "thumb": 1.04 if ii else 1.396,
        "robot": robot,
        "spread": 0.031 if i in (2, 4) else 0.017,
    }
