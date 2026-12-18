# Iron Man Mark III Suit-Up (webcam)

A Windows desktop app that assembles a 3D Iron Man Mark III armor on your hands and head, live from your webcam. Show an open palm to the camera and the gloves, gauntlets and helmet fly in and lock onto you, following your hand and head movements.

> Fan project for learning computer vision and 3D. Iron Man and the Mark III design belong to Marvel. The 3D model was built procedurally for this project; no external model is included.

| 3D model (Blender render) | Desktop app (demo mode) |
| --- | --- |
| ![Three-quarter view](mark3/inspection/Three-quarter.png) | ![Desktop app](mark3/inspection/Desktop.png) |

## How it works

- **Tracking:** MediaPipe tracks your hand, fingers and face from the webcam, on your own computer.
- **Trigger:** holding an open palm for about half a second starts the suit-up.
- **Assembly:** a 5.28-second animation places each glove, gauntlet and helmet section, then keeps them attached to the tracked landmarks.
- **3D rendering:** Panda3D renders the armor model (`MarkIII.glb`), which was modelled in Blender (`MarkIII.blend`).
- **Demo mode:** without a camera, the suit-up plays on a 3D mannequin you can orbit and zoom.

## Tech stack

Python 3.12, MediaPipe, OpenCV, NumPy, Panda3D (with panda3d-gltf and simplepbr), Blender, PyInstaller

## Run it

On Windows with 64-bit Python 3.12, from this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\mark3\requirements.txt
.\.venv\Scripts\python.exe .\mark3\desktop.py
```

Controls, gesture tuning (`settings.json`), the offline self-check (`desktop.py --verify`) and how to build the Windows `.exe` (`build_windows.ps1`) are explained in [mark3/README.md](mark3/README.md). The packaged `.exe` is not included in this repository because it is over 400 MB.

## Folder structure

```text
iron-man-mark3/
└── mark3/
    ├── desktop.py          # Desktop app: window, camera, demo mode
    ├── tracking.py         # MediaPipe hand / face tracking and fitting
    ├── choreography.py     # Suit-up timing and palm gesture
    ├── build_model.py      # Blender script that builds the 3D model
    ├── build_look.py       # Studio lighting / reflection map
    ├── verify.py           # Offline checks, run with desktop.py --verify
    ├── settings.json       # Fit and gesture tuning
    ├── MarkIII.glb, .blend # 3D model
    ├── look/, inspection/  # Lighting files and preview renders
    └── THIRD_PARTY.md      # Licences
```

## Limitations

- Windows only (the build script and camera back ends are Windows-specific).
- Covers hands, gauntlets and helmet in the live view; the full body suit is in the 3D model only.
- Fast movement or partly hidden hands can make the armor lag or detach until tracking recovers.

## Author

**Bhavya Kumawat**, BCA student specialising in AI & ML. [GitHub](https://github.com/bhavya8kumawat)
