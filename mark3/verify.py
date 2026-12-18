"""Offline integration checks for the native rig and camera-independent input."""
import json
import struct
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
from panda3d.core import Filename
from choreography import BIND, DIGITS, finger_name, HAND_HEAD_DURATION as DURATION, HAND_HEAD_PARTS as PARTS, PalmLatch, locked, sample
from tracking import fist_closed, fit_fingers, hand_gesture, palm_open


def run(app, root):
    # The hands-and-head checks below run first, then the full suit is checked.
    app.suit = "hands"
    assert len(app.moves) == 22 and len(app.fit_nodes) == len(BIND)
    # Check the delivered GLB itself, independent of runtime choreography.
    raw = (root/"MarkIII.glb").read_bytes()
    assert raw[:4] == b"glTF"
    length, chunk = struct.unpack_from("<I4s",raw,12)
    assert chunk == b"JSON"
    document = json.loads(raw[20:20+length])
    assert len(document["meshes"]) >= 70 and len(document["materials"]) >= 7
    assert document["animations"] and len(document["animations"][0]["channels"]) >= 40
    for time in np.linspace(0,DURATION,198):
        app.set_pose(time)
        for name, attachment in PARTS.items():
            node = app.moves[name]
            assert node.getParent() == app.fit_nodes[attachment[0]]
            if locked(name,time,PARTS):
                assert node.getPos().length() < 1e-5 and abs(node.getSx()-1) < 1e-5
    app.start = monotonic()-DURATION-1
    app.taskMgr.step()
    app.graphicsEngine.renderFrame()
    app.graphicsEngine.renderFrame()
    assert app.visor.getHpr().length() < 1e-5
    assert not app.eyes.isHidden() and app.reactor.isHidden()
    assert all(node.isHidden() for name,node in app.moves.items() if name not in PARTS)
    assert app.node('Round Arc Reactor').getPos(app.reactor).length() < .001
    assert app.node('Narrow illuminated eye 1').getPos(app.eyes).length() < .001
    inspection = root/"inspection"
    if inspection.is_dir():
        app.win.saveScreenshot(Filename.fromOsSpecific(str(inspection/"Desktop.png")))
    app.reset()
    assert app.start is None and app.moves["Chest"].isHidden() and app.eyes.isHidden()

    # Simulate a held palm, a reset while held, release, then a fresh gesture.
    app.latch = PalmLatch(.5)
    outcomes = [app.latch.update(True,t) for t in (0,.25,.49,.51,.75,1)]
    assert outcomes == [False,False,False,True,False,False]
    app.begin(8)
    app.reset()
    assert not app.latch.update(True,1.5)
    assert not app.latch.update(False,1.6)
    assert not app.latch.update(True,1.7)
    assert not app.latch.update(False,1.8)
    assert not app.latch.update(False,2.0)
    assert not app.latch.update(True,2.1)
    assert app.latch.update(True,2.61)
    # A short tracking drop-out during the hold does not restart the timer.
    latch = PalmLatch(.5)
    assert [latch.update(o,t) for o,t in ((True,0),(False,.1),(True,.2),(True,.51))] == [False,False,False,True]
    hand = [SimpleNamespace(x=.5,y=.8,z=0) for _ in range(21)]
    for indices,x in zip(((5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)),
                         (.55,.51,.47,.43)):
        for i, y in zip(indices,(.62,.53,.48,.42)):
            hand[i] = SimpleNamespace(x=x,y=y,z=0)
    hand[4] = SimpleNamespace(x=.65,y=.63,z=0)
    assert palm_open(SimpleNamespace(landmark=hand),1.0)
    assert hand_gesture(SimpleNamespace(landmark=hand),1.0,{})[0] == "open"
    hand[20] = SimpleNamespace(x=.43,y=.50,z=0)
    assert palm_open(SimpleNamespace(landmark=hand),1.0)
    hand[8] = SimpleNamespace(x=.55,y=.60,z=0)
    assert not palm_open(SimpleNamespace(landmark=hand),1.0)
    # Fold every fingertip back below its middle joint to make a fist.
    for tip,x in ((8,.55),(12,.51),(16,.47),(20,.43)):
        hand[tip] = SimpleNamespace(x=x,y=.66,z=0)
    assert fist_closed(SimpleNamespace(landmark=hand),1.0)
    assert hand_gesture(SimpleNamespace(landmark=hand),1.0,{})[0] == "fist"

    # Exercise every digit against simulated straight and flexed landmarks.
    finger_points = [np.zeros(3) for _ in range(21)]
    for indices, bind in DIGITS.values():
        for i, point in zip(indices,bind):
            finger_points[i] = np.array(point)
    landmark = SimpleNamespace(landmark=finger_points)
    straight = fit_fingers("L",landmark,np.asarray,np.zeros(3),np.eye(3),1)
    assert len(straight) == 15 and len(app.fingers) == 30
    app.apply_fingers(straight,10)
    tip = finger_name("L","Index",2)
    previous = app.fingers[tip].getQuat()
    finger_points[8] = finger_points[7]+[0,-.019,0]
    curled = fit_fingers("L",landmark,np.asarray,np.zeros(3),np.eye(3),1)
    app.apply_fingers(curled,10.2)
    assert abs(previous.dot(app.fingers[tip].getQuat())) < .95
    app.apply_fingers({},11)
    assert app.fingers[tip].getTransform() == app.finger_bind[tip]

    # Move a locked rig anchor, then drive a deterministic tracking loss.
    app.apply_fits({"head":(np.array([.2,0,1.4]),np.eye(3),(.7,.7,.7))},30)
    app.set_pose(DURATION)
    assert abs(app.moves["Faceplate"].getX(app.render)-.2)<1e-5

    class NoFrameWorker:
        error = None
        def read(self):
            return None

    app.worker = NoFrameWorker()
    app.update_live(31)
    app.worker = None
    assert app.fit_nodes["head"].isHidden()
    # Full suit: every part attaches, locks, and the arc reactor lights up.
    app.worker = None
    app.suit = "full"
    for node in app.fit_nodes.values():
        node.show()
    from choreography import DURATION as FULL, PARTS as FULL_PARTS
    for time in np.linspace(0,FULL,120):
        app.set_pose(time)
    for name in FULL_PARTS:
        assert not app.moves[name].isHidden() and app.moves[name].getPos().length() < 1e-5
    assert not app.reactor.isHidden() and not app.eyes.isHidden()
    assert set(app.palm_glow) == {"L","R"}
    print("Passed: GLB geometry/animation, hands-and-head and full-suit assembly, reset, simulated palm, fist and rearm, articulated digits, fitted anchor attachment and tracking loss.")


