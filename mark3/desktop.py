"""Mark III | native Panda3D armor preview and webcam compositor."""
import argparse
import json
import sys
from math import cos, exp, sin, radians
from pathlib import Path
from time import monotonic

from tracking import CameraWorker, attachment_fits, basis, estimate_room_light, unit

import gltf
import numpy as np
import simplepbr
from direct.gui.DirectGui import DirectButton, DirectLabel
from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AmbientLight, CardMaker, DirectionalLight, Filename, Mat3, OrthographicLens,
    PerspectiveLens, Quat, Texture, Vec3, loadPrcFileData,
)

from choreography import BIND, DIGITS, HAND_HEAD_DURATION, HAND_HEAD_PARTS, PARTS, PalmLatch, finger_name, locked, sample

ROOT = Path(__file__).resolve().parent
loadPrcFileData("", """
window-title MARK III
win-size 1180 760
sync-video true
textures-power-2 none
framebuffer-multisample true
multisamples 4
show-frame-rate-meter false
audio-library-name null
""")

BUTTON = {
    "scale": .058, "text_fg": (.89,.94,1,1), "text_pos": (0,-.008),
    "frameColor": (.065,.10,.15,.94), "pad": (.25,.15), "relief": 1,
}


def orientation(matrix):
    transform = Mat3(*[float(item) for item in matrix.flat])
    quat = Quat()
    quat.setFromMatrix(transform)
    return quat


class MarkIII(ShowBase):
    def __init__(self, settings, offscreen=False):
        super().__init__(windowType="offscreen" if offscreen else None)
        if not self.win:
            raise RuntimeError("Panda3D could not initialize a graphics window.")
        self.settings = settings
        self.disableMouse()
        self.setBackgroundColor(.013,.023,.039)
        self.worker = None
        self.mode = "demo"
        self.latch = PalmLatch(settings["hold_seconds"])
        self.start = None
        self.has_started = False
        self.fits = {}
        self.last_frame = None
        self.image_aspect = 16 / 9
        self.azimuth, self.elevation, self.distance = 23, 9, 3.9
        self.previous_mouse = None
        self.dragging = False
        self.cam_lens_demo = PerspectiveLens()
        self.cam_lens_demo.setFov(39)
        self.cam_lens_demo.setNearFar(.05, 45)
        self.cam_lens_live = OrthographicLens()
        self.cam_lens_live.setNearFar(.1, 35)
        self.fit_nodes = {}
        self.moves = {}
        # glTF import may retain a top-level axis conversion. Keep all
        # anchor transforms in the coordinate frame the importer produced.
        self.model = self.render.attachNewNode(gltf.load_model(Filename.fromOsSpecific(str(ROOT/"MarkIII.glb"))))
        for name in BIND:
            self.fit_nodes[name] = self.node("FIT_"+name)
        for name in PARTS:
            self.moves[name] = self.node("MOVE_"+name)
        self.fingers = {name:self.node(name) for name in
                        (finger_name(side,digit,link) for side in "LR"
                         for digit in DIGITS for link in range(3))}
        self.finger_bind = {name:node.getTransform() for name,node in self.fingers.items()}
        self.last_finger = {}
        self.visor = self.node("HINGE_VisorForehead")
        self.mannequin = self.node("MANNEQUIN")
        self.eyes = self.node("LAMP_Eyes")
        self.reactor = self.node("LAMP_Reactor")
        self.bind = {name: node.getTransform(self.render) for name,node in self.fit_nodes.items()}

        studio = simplepbr.EnvMap.from_file_path(str(ROOT/"look"/"Studio.env"))
        simplepbr.init(enable_shadows=False, exposure=.8, use_normal_maps=False, env_map=studio)
        self.make_lights()
        self.make_video()
        self.make_ui()
        self.accept("escape", self.userExit)
        self.accept("r", self.reset)
        self.accept("mouse1", self.set_drag, [True])
        self.accept("mouse1-up", self.set_drag, [False])
        self.accept("wheel_up", self.zoom, [.90])
        self.accept("wheel_down", self.zoom, [1.10])
        self.accept("window-event", self.resize_live)
        self.taskMgr.add(self.tick, "suit-up")
        self.play_demo()

    def node(self, name):
        node = self.model.find("**/" + name)
        if node.isEmpty():
            raise RuntimeError(f"GLB is missing assembly node {name}")
        return node

    def make_lights(self):
        self.room_light = None
        self.light_rig = {}
        ambient = AmbientLight("Soft fill")
        self.render.setLight(self.render.attachNewNode(ambient))
        self.ambient = ambient
        for name, hpr in (
            ("Key light",(-24,-38,0)),
            ("Rim light",(154,-30,0)),
            ("Front fill",(30,-16,0)),
        ):
            light = DirectionalLight(name)
            node = self.render.attachNewNode(light)
            node.setHpr(*hpr)
            self.render.setLight(node)
            self.light_rig[name] = (light,node)
        self.studio_lighting()

    def studio_lighting(self):
        self.room_light = None
        self.ambient.setColor((.18,.20,.24,1))
        self.light_rig["Key light"][0].setColor((.83,.71,.59,1))
        self.light_rig["Key light"][1].setH(-24)
        self.light_rig["Rim light"][0].setColor((.33,.48,.72,1))
        self.light_rig["Front fill"][0].setColor((.21,.25,.31,1))

    def match_camera_lighting(self, frame):
        if not self.settings.get("match_room_lighting",True):
            return
        sample = estimate_room_light(frame)
        self.room_light = (sample if self.room_light is None
                           else self.room_light + (sample-self.room_light)*.075)
        brightness,balance,*tint = self.room_light
        tint = np.asarray(tint)
        key,key_node = self.light_rig["Key light"]
        key_node.setH(float(-14+balance*64))
        key.setColor((*map(float,brightness*tint*[.78,.74,.67]),1))
        self.ambient.setColor((*map(float,brightness*tint*[.14,.16,.19]),1))
        self.light_rig["Rim light"][0].setColor((.18,.23,.30,1))
        self.light_rig["Front fill"][0].setColor((*map(float,brightness*tint*.20),1))

    def make_video(self):
        self.video_texture = Texture("Local mirrored webcam")
        self.video_texture.setMinfilter(Texture.FTLinear)
        self.video_texture.setMagfilter(Texture.FTLinear)
        card = CardMaker("Webcam backdrop")
        card.setFrame(-.5,.5,-.5,.5)
        self.video = self.camera.attachNewNode(card.generate())
        self.video.setY(20)
        self.video.setTexture(self.video_texture)
        self.video.setBin("background", 0)
        self.video.setDepthTest(False)
        self.video.setDepthWrite(False)
        self.video.setLightOff()
        self.video.setShaderOff(10)
        self.video.hide()

    def make_ui(self):
        DirectLabel(parent=self.a2dTopLeft, pos=(.12,0,-.1), scale=.077,
                    text="MARK III", text_align=0, text_fg=(.94,.95,1,1), frameColor=(0,0,0,0))
        self.camera_info = DirectLabel(parent=self.a2dBottomRight,pos=(-.13,0,.105),
                                       scale=.046,text="",text_align=1,
                                       text_fg=(.68,.85,.96,1),frameColor=(.015,.025,.045,.8),
                                       pad=(.22,.15))
        self.status = DirectLabel(parent=self.a2dBottomLeft, pos=(.11,0,.105),
                                  scale=.051, text="", text_align=0, text_fg=(.68,.85,.96,1),
                                  frameColor=(.015,.025,.045,.8), pad=(.24,.16))
        for label, x, action in (
            ("Enable Camera",-.42,self.enable_camera), ("Play Demo",-1.02,self.play_demo),
            ("Reset",-1.56,self.reset),
        ):
            DirectButton(parent=self.a2dTopRight, pos=(x,0,-.11), text=label, command=action, **BUTTON)

    def set_drag(self, value):
        self.dragging = value
        self.previous_mouse = None

    def zoom(self, amount):
        if self.mode == "demo":
            self.distance = max(2,min(7,self.distance*amount))

    def orbit(self):
        if self.dragging and self.mouseWatcherNode is not None and self.mouseWatcherNode.hasMouse():
            mouse = tuple(self.mouseWatcherNode.getMouse())
            if self.previous_mouse is not None:
                self.azimuth += (mouse[0]-self.previous_mouse[0])*155
                self.elevation = max(-55,min(65,self.elevation+(mouse[1]-self.previous_mouse[1])*100))
            self.previous_mouse = mouse
        angle, climb = radians(self.azimuth), radians(self.elevation)
        d = self.distance
        self.camera.setPos(d*sin(angle)*cos(climb),-d*cos(angle)*cos(climb),.9+d*sin(climb))
        self.camera.lookAt(0,0,.9)

    def resize_live(self, *_):
        if self.mode != "live" or not self.win.getYSize():
            return
        aspect = self.win.getXSize()/self.win.getYSize()
        height = 2.25
        width = height * self.image_aspect
        # Fit the un-cropped camera canvas inside the native window.
        self.cam_lens_live.setFilmSize(max(width,height*aspect), max(height,width/aspect))
        self.video.setScale(width,1,height)
        self.film = (width,height)

    def set_pose(self, time):
        for name,node in self.moves.items():
            if name not in HAND_HEAD_PARTS:
                node.hide()
                continue
            pos, angle, size = sample(name,time,HAND_HEAD_PARTS)
            node.setPos(*pos)
            node.setScale(max(.015,size))
            node.show() if size > .001 else node.hide()
            node.setHpr(0,0 if name == "Faceplate" else angle,0)
        self.eyes.setScale(1)
        self.eyes.show() if locked('Faceplate',time,HAND_HEAD_PARTS) else self.eyes.hide()
        self.reactor.setScale(1)
        self.reactor.hide()
        self.visor.setHpr(0,sample("Faceplate",time,HAND_HEAD_PARTS)[1],0)

    def begin(self, time):
        self.start = time
        self.has_started = True

    def reset(self):
        self.start = None
        self.has_started = False
        # Keep the gesture latch, so a still-held palm cannot retrigger reset.
        self.set_pose(-1)
        self.status["text"] = ("Demo reset  |  Play Demo to restart" if self.mode == "demo"
                               else "Hold one open palm to assemble")

    def stop_camera(self):
        if self.worker is not None:
            self.worker.stop.set()
            self.worker = None

    def play_demo(self):
        self.stop_camera()
        self.restore_fingers()
        self.studio_lighting()
        self.mode = "demo"
        self.camera_info["text"] = ""
        self.video.hide()
        self.cam.node().setLens(self.cam_lens_demo)
        self.mannequin.show()
        for name,node in self.fit_nodes.items():
            node.setTransform(self.render,self.bind[name])
            node.show()
        self.begin(monotonic())
        self.set_pose(0)
        self.status["text"] = "Demo  |  Drag to orbit  |  Scroll to zoom"

    def enable_camera(self):
        if self.worker is not None and not self.worker.error:
            return
        self.stop_camera()
        self.mode = "live"
        self.mannequin.hide()
        self.video.hide()
        self.cam.node().setLens(self.cam_lens_live)
        self.camera.setPos(0,-10,0)
        self.camera.lookAt(0,0,0)
        self.fits.clear()
        self.restore_fingers()
        self.last_frame = None
        self.camera_info["text"] = ""
        for node in self.fit_nodes.values():
            node.hide()
        self.resize_live()
        self.latch = PalmLatch(self.settings["hold_seconds"])
        self.reset()
        self.worker = CameraWorker(self.settings["camera_index"],self.settings)
        self.status["text"] = "Opening local camera..."

    def apply_fits(self, fitted, now):
        for name, (position, axes, scale) in fitted.items():
            rotation = orientation(axes)
            scale = np.asarray(scale)*self.settings["armor_scale"]
            past = self.fits.get(name)
            if past is not None and now-past[3] < self.settings["tracking_timeout"]:
                old, old_axes, old_scale, stamp = past
                dt = max(.001,now-stamp)
                speed = np.linalg.norm(position-old)/dt
                latency = self.settings["smoothing_seconds"]/(1+min(speed,3)*1.35)
                alpha = 1-exp(-dt/max(.001,latency))
                position = old + (position-old)*alpha
                scale = old_scale + (scale-old_scale)*alpha
                # Blend bases, then orthogonalize to avoid a sheared rigid part.
                u,_,v = np.linalg.svd(old_axes + (axes-old_axes)*alpha)
                axes = u @ v
                if np.linalg.det(axes) < 0:
                    u[:,-1] *= -1
                    axes = u @ v
                rotation = orientation(axes)
            self.fits[name] = (position,axes,scale,now)
            node = self.fit_nodes[name]
            node.setPos(self.render,*map(float,position))
            node.setQuat(self.render,rotation)
            node.setScale(self.render,*map(float,scale))
            node.show()

    def connect_wrists(self, fitted):
        """Aim each visible gauntlet at the same smoothed wrist as its glove."""
        for side in "LR":
            elbow, wrist = "elbow_"+side, "wrist_"+side
            if elbow not in fitted or wrist not in fitted:
                continue
            node = self.fit_nodes[elbow]
            start, axes, scale, _ = self.fits[elbow]
            end = self.fits[wrist][0]
            delta = start-end
            up = unit(delta)
            if up is None:
                continue
            aligned = basis(np.cross(axes[1],up),up)
            if aligned is None:
                continue
            node.setQuat(self.render,orientation(aligned))
            node.setScale(self.render,float(scale[0]),float(scale[1]),
                          float(np.clip(np.linalg.norm(delta)/.246,.25,2.8)))

    def restore_fingers(self):
        self.last_finger.clear()
        for name,node in self.fingers.items():
            node.setTransform(self.finger_bind[name])

    def apply_fingers(self, fitted, now):
        for name,node in self.fingers.items():
            last = self.last_finger.get(name)
            if name not in fitted:
                if last is not None and now-last > self.settings["tracking_timeout"]:
                    node.setTransform(self.finger_bind[name])
                    self.last_finger.pop(name,None)
                continue
            position, axes, scale = fitted[name]
            target = orientation(axes)
            alpha = 1 if last is None else 1-exp(-max(.001,now-last)/.039)
            previous = node.getQuat()
            if previous.dot(target) < 0:
                target = -target
            rotation = previous*(1-alpha) + target*alpha
            rotation.normalize()
            node.setPos(node.getPos()*(1-alpha) + Vec3(*position)*alpha)
            node.setQuat(rotation)
            node.setScale(node.getScale()*(1-alpha) + Vec3(*scale)*alpha)
            self.last_finger[name] = now

    def update_live(self, now):
        if self.worker is None:
            return
        if self.worker.error:
            self.status["text"] = self.worker.error
            self.video.hide()
        data = self.worker.read()
        if data is not None and (data.captured_at is None or now-data.captured_at < .65):
            height,width = data.image.shape[:2]
            self.match_camera_lighting(data.image)
            self.camera_info["text"] = f"Camera {width} ? {height}"
            if (width,height) != (self.video_texture.getXSize(),self.video_texture.getYSize()):
                self.video_texture.setup2dTexture(width,height,Texture.TUnsignedByte,Texture.FRgb8)
                self.image_aspect = width/height
                self.resize_live()
            self.video_texture.setRamImageAs(data.image[::-1].tobytes(),"BGR")
            self.video.show()
            fingers = {}
            fitted = attachment_fits(data,self.film,self.settings,fingers)
            self.apply_fits(fitted,now)
            self.connect_wrists(fitted)
            self.apply_fingers(fingers,now)
            self.last_frame = now
            if self.latch.update(data.opened,now) and not self.has_started:
                self.begin(now)
            if not self.has_started:
                if data.opened:
                    self.status["text"] = "Keep your palm open..."
                elif not any(anchor in fitted for anchor in ("head","wrist_L","wrist_R")):
                    self.status["text"] = "Show your face and one hand"
                else:
                    self.status["text"] = "Hold one open palm to assemble"
        elif self.last_frame is not None and now-self.last_frame > self.settings["tracking_timeout"]:
            self.latch.update(False,now)
        for name,node in self.fit_nodes.items():
            fit = self.fits.get(name)
            if fit is None or now-fit[3] > self.settings["tracking_timeout"]:
                node.hide()

    def tick(self, task):
        now = monotonic()
        if self.mode == "live":
            self.update_live(now)
        else:
            self.orbit()
        if self.start is not None:
            t = min(HAND_HEAD_DURATION,now-self.start)
            self.set_pose(t)
            if self.mode == "live" and self.worker is not None and not self.worker.error:
                self.status["text"] = "Suit locked" if t == HAND_HEAD_DURATION else "Assembling armor"
        return task.cont

    def destroy(self):
        if hasattr(self,"worker"):
            self.stop_camera()
        super().destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int)
    parser.add_argument("--camera-only",action="store_true", help="Open the camera immediately")
    parser.add_argument("--settings",type=Path,default=(Path(sys.executable).parent if getattr(sys,'frozen',False) else ROOT)/'settings.json')
    parser.add_argument('--verify',action='store_true',help='Run the offline verification suite')
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text(encoding="utf-8-sig"))
    if args.camera is not None:
        settings["camera_index"] = args.camera
    app = MarkIII(settings,offscreen=args.verify)
    if args.verify:
        try:
            from verify import run
            run(app,ROOT)
        finally:
            app.destroy()
        return
    if args.camera_only:
        app.enable_camera()
    try:
        app.run()
    finally:
        app.destroy()


if __name__ == "__main__":
    main()






