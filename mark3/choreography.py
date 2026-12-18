"""Shared rigid-body rig and assembly choreography, in metres and seconds."""
from math import sin, pi

# Each bind anchor corresponds to a tracked anatomical attachment.
BIND = {
    "pelvis": (0, 0, .99), "chest": (0, 0, 1.48), "head": (0, 0, 1.70),
}
for side, sign in (("L", 1), ("R", -1)):
    for segment, x, y, z in (
        ("shoulder", .224, 0, 1.49), ("elbow", .297, 0, 1.21),
        ("wrist", .350, -.015, .97), ("hip", .106, 0, .99),
        ("knee", .127, 0, .55), ("ankle", .148, 0, .105),
    ):
        BIND[f"{segment}_{side}"] = (sign * x, y, z)

# name, rig anchor, start time, travel duration, local arrival offset and rotation.
PARTS = {}
def add(name, anchor, start, duration, offset, degrees=0):
    PARTS[name] = (anchor, start, duration, offset, degrees)

for side, sign in (("L", 1), ("R", -1)):
    delay = 0 if sign == 1 else .17
    for name, anchor, start, duration, offset, angle in (
        ("Glove", "wrist", 0, .85, (.67, -.36, -.25), -48),
        ("Gauntlet", "elbow", .40, .98, (.86, .20, -.13), 48),
        ("UpperArm", "shoulder", 1.20, .94, (.83, .27, .29), -38),
        ("Pauldron", "shoulder", 1.60, .87, (.56, -.26, .49), 42),
        ("Thigh", "hip", 2.94, .92, (.65, -.48, -.19), -50),
        ("Knee", "knee", 3.25, .92, (.58, -.55, .12), 55),
        ("Shin", "knee", 3.90, .92, (.77, .36, -.15), -40),
        ("Boot", "ankle", 4.19, .86, (.55, -.54, -.21), 35),
        ("Shell", "head", 4.80, .75, (.66, .12, .32), 55),
    ):
        dx, dy, dz = offset
        add(f"{name}_{side}", f"{anchor}_{side}" if anchor != "head" else anchor,
            start + delay, duration, (dx * sign, dy, dz), angle * sign)

add("Abdomen", "pelvis", 2.40, .98, (0, .76, -.16), 46)
add("Chest", "chest", 2.17, .98, (0, -.95, .21), -42)
add("Jaw", "head", 5.28, .73, (0, -.48, -.25), 44)
add("Faceplate", "head", 5.30, 1.12, (0, -.19, .09), -105)
DURATION = 6.55
FPS = 30

HAND_HEAD_ORDER = ("Glove_L", "Glove_R", "Gauntlet_L", "Gauntlet_R",
                   "Shell_L", "Shell_R", "Jaw", "Faceplate")
HAND_HEAD_STEP = .66
HAND_HEAD_PARTS = {
    name: (PARTS[name][0], i*HAND_HEAD_STEP, HAND_HEAD_STEP,
           PARTS[name][3], PARTS[name][4])
    for i,name in enumerate(HAND_HEAD_ORDER)
}
HAND_HEAD_DURATION = len(HAND_HEAD_ORDER)*HAND_HEAD_STEP

def sample(name, time, parts=PARTS):
    _, start, duration, offset, angle = parts[name]
    u = max(0, min(1, (time - start) / duration))
    # A curved approach, then a short overshoot and settle at the attachment.
    a = min(1, u / .83)
    eased = a * a * (3 - 2 * a)
    settle = sin(pi * (u - .83) / .17) * .045 if .83 < u < 1 else 0.0
    dx, dy, dz = (v * (1 - eased - settle) for v in offset)
    dz += sin(pi * a) * .12
    # Zero scale before launch, then fast reveal while the part enters.
    scale = max(.0001, min(1, u * 13))
    return (dx, dy, dz), angle * (1 - eased - settle), scale

def locked(name, time, parts=PARTS):
    _, start, duration, _, _ = parts[name]
    return time >= start + duration

class PalmLatch:
    """Fire once after a gesture is held. Brief tracking drop-outs (shorter
    than grace) do not restart the hold timer or re-arm the latch."""
    def __init__(self, seconds=.5, grace=.15):
        self.seconds = seconds
        self.grace = grace
        self.since = None
        self.missed = None
        self.latched = False

    def update(self, opened, now):
        if not opened:
            if self.since is not None:
                if self.missed is None:
                    self.missed = now
                if now - self.missed < self.grace:
                    return False
            self.since = None
            self.missed = None
            self.latched = False
            return False
        self.missed = None
        if self.since is None:
            self.since = now
        if not self.latched and now - self.since >= self.seconds:
            self.latched = True
            return True
        return False


def visor_angle(time):
    """Hold the visor open until the jaw seats, then swing it closed."""
    if time <= 6.01:
        return -105
    progress = min(1, (time-6.01)/.41)
    return -105 * (1-progress*progress*(3-2*progress))


# MediaPipe's four points per digit, with matching rig coordinates in metres.
DIGITS = {
    "Thumb": ((1,2,3,4), ((-.024,0,-.027),(-.042,0,-.045),(-.055,0,-.063),(-.065,0,-.079))),
    "Index": ((5,6,7,8), ((-.033,0,-.085),(-.035,0,-.118),(-.036,0,-.139),(-.037,0,-.158))),
    "Middle": ((9,10,11,12), ((-.011,0,-.092),(-.011,0,-.129),(-.011,0,-.151),(-.011,0,-.171))),
    "Ring": ((13,14,15,16), ((.011,0,-.090),(.012,0,-.124),(.013,0,-.145),(.013,0,-.163))),
    "Pinky": ((17,18,19,20), ((.033,0,-.082),(.036,0,-.108),(.038,0,-.127),(.039,0,-.143))),
}


def finger_name(side, digit, link):
    return f"FINGER_{side}_{digit}_{link+1}"
