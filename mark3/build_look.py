"""Author a local HDR studio environment and a directional metal grain map."""
from pathlib import Path

import cv2
import numpy as np
from panda3d.core import Filename, Texture
from simplepbr import EnvMap
from simplepbr._ibl_funcs_cpu import calc_vector

ROOT = Path(__file__).resolve().parent
LOOK = ROOT / "look"
LOOK.mkdir(exist_ok=True)


def lighting(directions):
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    color = np.broadcast_to([.07,.08,.10], directions.shape).copy()
    # Each panel has independent horizontal and vertical falloff.
    for position, intensity, sw, sh in (
        ((-.52,-.78,.56),(5.4,4.45,3.4),.15,.53),
        ((.65,-.5,.32),(3.9,2.65,1.55),.12,.45),
        ((-.40,.60,.42),(1.55,2.30,3.9),.17,.40),
        ((0,-.10,.98),(2.25,2.46,2.65),.42,.18),
        ((.08,-.98,-.13),(.32,.41,.50),.56,.42),
    ):
        normal = np.asarray(position, dtype=float)
        normal /= np.linalg.norm(normal)
        u = np.cross(normal,(0,0,1))
        u /= np.linalg.norm(u)
        v = np.cross(u,normal)
        facing = directions @ normal
        panel = np.exp(-((directions @ u)/sw)**4-((directions @ v)/sh)**4)
        color += (panel * np.maximum(facing,0)**8)[...,None] * intensity
    return color.astype(np.float32)


def main():
    size = 48
    directions = np.array([[[calc_vector(size,face,x,y) for x in range(size)]
                             for y in range(size)] for face in range(6)])
    # simplepbr's cube lookup uses the OpenGL vertical axis as up.
    directions = directions[..., [0,2,1]]
    directions[...,1] *= -1
    cube = Texture("Mark III studio")
    cube.setupCubeMap(size,Texture.TFloat,Texture.FRgb32)
    cube.setRamImageAs(lighting(directions).tobytes(),"RGB")
    studio = EnvMap(cube,prefiltered_size=48,prefiltered_samples=32,blocking_prepare=True)
    studio.write(Filename.fromOsSpecific(str(LOOK/"Studio.env")))

    theta = (np.arange(512)+.5)*2*np.pi/512-np.pi
    latitude = np.pi/2-(np.arange(256)+.5)*np.pi/256
    theta, latitude = np.meshgrid(theta,latitude)
    sphere = np.stack((np.cos(theta)*np.cos(latitude),
                       np.sin(theta)*np.cos(latitude),np.sin(latitude)),axis=-1)
    assert cv2.imwrite(str(LOOK/"Studio.hdr"),lighting(sphere)[...,::-1])

    rng = np.random.default_rng(1567)
    scratch = rng.normal(0,1,(256,512)).astype(np.float32)
    grain = cv2.GaussianBlur(scratch,(3,39),sigmaX=.52,sigmaY=10)
    grain = np.uint8(np.clip(61+grain*82,36,94))
    assert cv2.imwrite(str(LOOK/"Brushed.png"),grain)


if __name__ == "__main__":
    main()
