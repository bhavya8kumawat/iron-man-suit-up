"""On-device webcam processing and tracked rigid attachment transforms."""
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic, sleep
import sys

import cv2
import mediapipe as mp
import numpy as np

from choreography import DIGITS, finger_name


def unit(vector):
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-5 else None


def basis(right, up):
    x = unit(right)
    if x is None:
        return None
    y = unit(np.cross(up, x))
    return None if y is None else np.array([x, y, np.cross(x, y)])


FINGERS = ((5,6,8),(9,10,12),(13,14,16),(17,18,20))


def hand_points(hand, aspect):
    return np.array([(p.x * aspect, p.y, p.z * aspect) for p in hand.landmark])


def finger_extended(points, mcp, pip, tip, extension):
    wrist = points[0]
    a, b = unit(points[pip]-points[mcp]), unit(points[tip]-points[pip])
    return (a is not None and b is not None and np.dot(a,b) >= extension
            and np.linalg.norm(points[tip]-wrist) >= np.linalg.norm(points[pip]-wrist)*1.13)


def palm_open(hand, aspect, extension=.72, thumb_spread=.51):
    """Use wrist distance and joint angles for fingers; require thumb spread.

    Index and middle must be straight. One of ring or pinky may read as bent,
    because MediaPipe often loses those two when the hand is tilted."""
    points = hand_points(hand, aspect)
    width = np.linalg.norm(points[5] - points[17])
    if width < .01:
        return False
    straight = [finger_extended(points, *finger, extension) for finger in FINGERS]
    if not (straight[0] and straight[1] and sum(straight) >= 3):
        return False
    return np.linalg.norm(points[4] - points[5]) > width * thumb_spread


def fist_closed(hand, aspect):
    """All four fingertips are folded back towards the wrist."""
    points = hand_points(hand, aspect)
    wrist = points[0]
    if np.linalg.norm(points[5] - points[17]) < .01:
        return False
    return all(np.linalg.norm(points[tip]-wrist) < np.linalg.norm(points[pip]-wrist)*1.02
               for _, pip, tip in FINGERS)


def hand_gesture(hand, aspect, settings):
    """Return (state, x, y): state is open, fist or other; x, y is the palm centre."""
    if palm_open(hand, aspect, settings.get("finger_extension",.72),
                 settings.get("thumb_spread",.51)):
        state = "open"
    elif fist_closed(hand, aspect):
        state = "fist"
    else:
        state = "other"
    centre = [hand.landmark[i] for i in (0,5,17)]
    return state, sum(p.x for p in centre)/3, sum(p.y for p in centre)/3


def matches_wrist(hand, pose, aspect):
    if pose is None:
        return False
    wrist = hand.landmark[0]
    for name in ("LEFT_WRIST", "RIGHT_WRIST"):
        tracked = pose.landmark[mp.solutions.pose.PoseLandmark[name].value]
        distance = np.hypot((tracked.x-wrist.x)*aspect,tracked.y-wrist.y)
        if tracked.visibility > .32 and distance < .16:
            return True
    return False


def preview_image(bgr, settings):
    """Mirror and lightly sharpen the native-size preview, after inference."""
    preview = cv2.flip(bgr,1)
    strength = float(np.clip(settings.get("preview_sharpen",.24),0,.6))
    if strength:
        blurred = cv2.GaussianBlur(preview,(3,3),.8)
        preview = cv2.addWeighted(preview,1+strength,blurred,-strength,0)
    return preview


def estimate_room_light(mirrored_bgr):
    """Estimate brightness, color cast, and left/right balance from the room."""
    sample = mirrored_bgr[::16,::16,::-1].astype(np.float32)/255
    # Use the outer quarters so a face or glove near the center contributes less.
    quarter = max(1,sample.shape[1]//4)
    sides = []
    for strip in (sample[:,:quarter],sample[:,-quarter:]):
        # Limit clipped windows and tiny bright light sources.
        sides.append(np.mean(np.clip(strip,.06,.90)**2.2,axis=(0,1)))
    left,right = sides
    mean = (left+right)*.5
    value = max(.015,float(mean @ np.array([.2126,.7152,.0722])))
    brightness = float(np.clip((value/.24)**.38,.48,1.36))
    tint = 1+.4*(np.clip(mean/value,.48,1.65)-1)
    balance = float(np.clip((right.mean()-left.mean()) /
                            max(.05,right.mean()+left.mean()),-.65,.65))
    return np.array([brightness,balance,*tint])


@dataclass
class TrackingFrame:
    image: np.ndarray
    pose: object
    world: object
    face: object
    opened: bool
    hands: tuple = ()
    captured_at: float | None = None
    hand_sides: tuple = ()
    gestures: tuple = ()


class CameraWorker:
    def __init__(self, index, settings=None):
        self.settings = settings or {}
        self.latest = Queue(maxsize=1)
        self.stop = Event()
        self.error = None
        self.thread = Thread(target=self.capture, args=(index,), daemon=True)
        self.thread.start()

    def open_camera(self, index):
        choices = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
        preferred = self.settings.get("camera_backend", "auto")
        order = ("dshow", "msmf", "auto") if sys.platform == "win32" else ("auto",)
        if preferred != "auto" and preferred in choices:
            order = (preferred, *(name for name in order if name != preferred))
        width = self.settings.get("camera_width",1920)
        height = self.settings.get("camera_height",1080)
        prefer_mjpeg = self.settings.get("camera_mjpeg",True)
        modes = ((name,mjpeg) for name in order
                 for mjpeg in ((True,False) if prefer_mjpeg else (False,)))
        for name,mjpeg in modes:
            if self.stop.is_set():
                break
            capture = cv2.VideoCapture(index,choices[name])
            if capture.isOpened():
                if mjpeg:
                    capture.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*"MJPG"))
                capture.set(cv2.CAP_PROP_FRAME_WIDTH,width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT,height)
                capture.set(cv2.CAP_PROP_FPS,30)
                capture.set(cv2.CAP_PROP_BUFFERSIZE,1)
                for _ in range(4):
                    if self.stop.is_set():
                        break
                    ok, frame = capture.read()
                    if ok and frame is not None and frame.size:
                        return capture, frame
                    sleep(.055)
            capture.release()
        return None, None

    def capture(self, index):
        capture = None
        try:
            capture, bgr = self.open_camera(index)
            if capture is None:
                if not self.stop.is_set():
                    self.error = f"Camera {index} unavailable. Check camera access or try another index."
                return
            api = mp.solutions
            detect = self.settings.get("min_detection_confidence", .55)
            tracking = self.settings.get("min_tracking_confidence", .60)
            max_width = self.settings.get("inference_width", 640)
            with api.pose.Pose(model_complexity=1, min_detection_confidence=detect,
                               min_tracking_confidence=tracking) as body, api.hands.Hands(
                max_num_hands=2, model_complexity=int(self.settings.get("hand_model_complexity",1)), min_detection_confidence=detect,
                min_tracking_confidence=tracking,
            ) as hands, api.face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=detect,
                                               min_tracking_confidence=tracking) as mesh:
                misses = 0
                while not self.stop.is_set():
                    stamp = monotonic()
                    if bgr is None:
                        ok, bgr = capture.read()
                        if not ok or bgr is None or not bgr.size:
                            bgr = None
                            misses += 1
                            if misses >= 10:
                                self.error = "Camera stopped delivering frames. Select Enable Camera to retry."
                                break
                            sleep(.035)
                            continue
                    misses = 0
                    height, width = bgr.shape[:2]
                    source = bgr if width <= max_width else cv2.resize(
                        bgr,(max_width,round(height*max_width/width)),interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    pose = body.process(rgb)
                    hand_result = hands.process(rgb)
                    hand = hand_result.multi_hand_landmarks or ()
                    face = mesh.process(rgb).multi_face_landmarks
                    gestures = tuple(hand_gesture(item,width/height,self.settings) for item in hand)
                    # A palm only counts when it belongs to the tracked person,
                    # which filters out hands of people in the background.
                    opened = any(gesture[0] == "open"
                                 and (face or matches_wrist(item,pose.pose_landmarks,width/height))
                                 for item,gesture in zip(hand,gestures))
                    result = TrackingFrame(preview_image(bgr,self.settings), pose.pose_landmarks,
                                           pose.pose_world_landmarks, face[0] if face else None,
                                           opened,tuple(hand),stamp,
                                           tuple(item.classification[0].label[0]
                                                 for item in hand_result.multi_handedness or ()),
                                           gestures)
                    bgr = None
                    try:
                        self.latest.put_nowait(result)
                    except Full:
                        self.read()
                        self.latest.put_nowait(result)
        except (RuntimeError, OSError, ValueError, cv2.error) as error:
            self.error = str(error)
        finally:
            if capture is not None:
                capture.release()

    def read(self):
        try:
            return self.latest.get_nowait()
        except Empty:
            return None


# Mapping accounts for the mirror. Model-left appears on the viewer's right.
JOINTS = {f"{key}_{side}": f"{anatomical}_{key.upper()}"
          for side, anatomical in (("L","RIGHT"),("R","LEFT"))
          for key in ("shoulder","elbow","wrist","hip","knee","ankle")}


def attachment_fits(result, film, settings, finger_fits=None):
    """Fuse pixel anchors with estimated local depth and return rigid 3D frames."""
    width, height = film
    image = result.pose.landmark if result.pose is not None else None
    world = result.world.landmark if result.world else None
    pose_api = mp.solutions.pose.PoseLandmark
    threshold = settings["visibility"]
    points = {}
    depth_scale = 1.0
    shoulders_idx = [pose_api[f"{side}_SHOULDER"].value for side in ("LEFT","RIGHT")]
    if world is not None and image is not None:
        a, b = (image[i] for i in shoulders_idx)
        aw, bw = (world[i] for i in shoulders_idx)
        physical = np.hypot(aw.x-bw.x, aw.y-bw.y)
        if physical > .11 and min(a.visibility,b.visibility) > threshold:
            projected = np.hypot((a.x-b.x)*width, (a.y-b.y)*height)
            depth_scale = np.clip(projected/physical,.32,2.7)
    for name, joint in JOINTS.items() if image is not None else ():
        i = pose_api[joint].value
        lm = image[i]
        if lm.visibility < threshold or not (0 <= lm.x <= 1 and 0 <= lm.y <= 1):
            continue
        depth = world[i].z*depth_scale if world is not None else lm.z * width
        points[name] = np.array([(0.5-lm.x)*width, depth, (.5-lm.y)*height])

    def pair(name):
        left, right = points.get(name+"_L"), points.get(name+"_R")
        return None if left is None or right is None else (left,right)

    shoulders, hips = pair("shoulder"), pair("hip")
    fits = {}
    torso_basis = np.eye(3)
    body_scale = 1.0
    if shoulders is not None:
        left, right = shoulders
        center = (left + right) / 2
        body_scale = np.clip(np.linalg.norm(left-right)/.448,.30,2.5)
        pelvis = (hips[0]+hips[1])/2 if hips is not None else center + [0,0,-.49*body_scale]
        orientation = basis(left-right, center-pelvis)
        if orientation is not None:
            torso_basis = orientation
            fits["chest"] = (center, orientation, (body_scale,)*3)
            if hips is not None:
                torso_length = max(.2,np.linalg.norm(center-pelvis)/.49)
                fits["pelvis"] = (pelvis, orientation, (body_scale,body_scale,torso_length))
    elif hips is not None:
        left, right = hips
        orientation = basis(left-right,np.array([0,0,1]))
        if orientation is not None:
            torso_basis = orientation
            body_scale = np.clip(np.linalg.norm(left-right)/.212,.30,2.5)
            fits["pelvis"] = ((left+right)/2,orientation,(body_scale,)*3)

    # Keep the local forward direction close to the torso forward direction.
    for side in "LR":
        for first, last, length in (("shoulder","elbow",.289),("elbow","wrist",.246),
                                    ("hip","knee",.441),("knee","ankle",.445)):
            name = first + "_" + side
            a, b = points.get(name), points.get(last + "_" + side)
            if a is None or b is None:
                continue
            up = unit(a-b)
            if up is None:
                continue
            cross = np.cross(torso_basis[1],up)
            orientation = basis(cross,up)
            if orientation is None:
                continue
            stretch = np.clip(np.linalg.norm(a-b)/length,.25,2.8)
            fits[name] = (a, orientation, (body_scale,body_scale,stretch))
            if last == "wrist":
                fits["wrist_"+side] = (b,orientation,(body_scale,)*3)
            if last == "ankle":
                fits["ankle_"+side] = (b,torso_basis,(body_scale,)*3)

    # Match each hand mesh to an anatomical wrist before changing glove pose.
    remaining = list(range(len(result.hands)))
    for name in ("wrist_L","wrist_R"):
        if not remaining:
            break
        fit = fits.get(name)
        wrist = points.get(name) if fit is None else fit[0]
        depth = 0 if wrist is None else wrist[1]

        def project(lm):
            return np.array([(.5-lm.x)*width,depth+lm.z*width,(.5-lm.y)*height])

        def distance(i):
            return np.linalg.norm((project(result.hands[i].landmark[0])-wrist)[[0,2]])

        candidates = [i for i in remaining if i < len(result.hand_sides)
                      and result.hand_sides[i] == name[-1]]
        if wrist is None:
            if not candidates:
                continue
            match = candidates[0]
        else:
            match = min(remaining,key=distance)
            if distance(match) > max(.075,.11*body_scale):
                continue
        remaining.remove(match)
        origin, index, middle, ring, pinky = (project(result.hands[match].landmark[i])
                                              for i in (0,5,9,13,17))
        if abs(origin[0]) >= width/2 or abs(origin[2]) >= height/2:
            continue
        span = index-pinky
        # Both gloves use 'front' on the palm side. The thumb is mirrored in the mesh.
        right = -span if name.endswith("_L") else span
        palm_axis = origin-(index+middle+ring+pinky)/4
        hand_axes = basis(right,palm_axis)
        if hand_axes is None:
            continue
        palm_width = np.linalg.norm(span)/.068
        palm_length = np.linalg.norm(palm_axis)/.087
        palm_size = np.clip(.55*palm_width+.45*palm_length,
                            body_scale*.58 if fit else .22,body_scale*1.7 if fit else 3.5)
        fits[name] = (origin,hand_axes,(palm_size,)*3)
        if finger_fits is not None:
            finger_fits.update(fit_fingers(
                name[-1],result.hands[match],project,origin,hand_axes,palm_size
            ))

    if result.face is not None:
        face = result.face.landmark
        depth = float(np.mean([point[1] for point in shoulders])) if shoulders is not None else 0
        nose = image[pose_api.NOSE.value] if image is not None else None
        if world is not None and nose is not None and nose.visibility >= threshold:
            depth = world[pose_api.NOSE.value].z * depth_scale + .08 * body_scale

        def face_point(i):
            lm = face[i]
            return np.array([(.5-lm.x)*width, depth+lm.z*width, (.5-lm.y)*height])

        x1, x2 = face_point(234), face_point(454)
        left, right = sorted((x1,x2), key=lambda point:point[0], reverse=True)
        top, bottom = face_point(10), face_point(152)
        orientation = basis(left-right,top-bottom)
        center = (top+bottom)/2
        if orientation is not None and abs(center[0]) < width/2 and abs(center[2]) < height/2:
            width_scale = np.clip(np.linalg.norm(left-right)/.165,.23,3.5)
            height_scale = np.clip(np.dot(top-bottom,orientation[2])/.184,.23,3.5)
            coverage = settings.get("helmet_coverage",1.12)
            scales = (width_scale*coverage,
                      np.sqrt(width_scale*height_scale)*coverage,
                      height_scale*coverage)
            # Face Mesh describes the front surface. Place the shell's origin
            # behind that surface so the armor encloses the head.
            center += orientation[1]*.048*scales[1]
            center -= orientation[2]*.012*scales[2]
            fits["head"] = (center, orientation, scales)
    return fits


def fit_fingers(side, hand, project, origin, hand_axes, palm_size):
    """Convert every visible phalanx to its own rigid glove-local transform."""
    points = np.array([project(landmark) for landmark in hand.landmark])
    local = (points-origin) @ hand_axes.T / palm_size
    fitted = {}
    for digit, (indices, rest) in DIGITS.items():
        for link, (a,b) in enumerate(zip(indices,indices[1:])):
            delta = local[a]-local[b]
            if not np.isfinite([local[a],delta]).all():
                continue
            up = unit(delta)
            if up is None:
                continue
            axes = basis(np.cross((0,1,0),up),up)
            if axes is None:
                axes = basis(np.array([1,0,0]),up)
            if axes is None:
                continue
            length = np.linalg.norm(np.array(rest[link+1])-rest[link])
            stretch = np.clip(np.linalg.norm(delta)/length,.32,2.2)
            fitted[finger_name(side,digit,link)] = (local[a],axes,(1,1,stretch))
    return fitted
