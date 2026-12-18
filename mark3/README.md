# Mark III suit-up

A native Windows desktop app with a rigid 3D armor rig, local MediaPipe tracking, and a 5.28-second hands-and-head assembly sequence. The desktop version installs each glove, gauntlet, and helmet section separately. The Blender project and GLB retain the full suit and its original timeline. The model is a stylized procedural interpretation of the supplied Mark III and open-helmet references.

## Launch on Windows

From the parent workspace, run the packaged app with PowerShell:

```powershell
& .\mark3\WindowsWristFit\MarkIII\MarkIII.exe
```

Close any previous Mark III window before enabling the camera in this build. Keep the executable and its `_internal` folder together. The app opens in mannequin demo mode.

To run the desktop source using this workspace's Python 3.12 environment:

```powershell
& .\.venv\Scripts\python.exe .\mark3\desktop.py
```

On a fresh Windows machine with 64-bit Python 3.12:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r .\mark3\requirements.txt
& .\.venv\Scripts\python.exe .\mark3\desktop.py
```

## Demo and webcam

- **Play Demo** restarts the sequence on the 3D mannequin. Drag to orbit and use the mouse wheel to zoom.
- **Enable Camera** uses the default webcam. Windows needs camera access and **Let desktop apps access your camera** enabled under **Settings → Privacy & security → Camera**. Close other apps using the webcam.
- Keep your face and hands in the mirrored preview. Keep your elbows visible for gauntlet tracking. Show one open palm to the webcam for about half a second. You can lower it once assembly begins.
- After the suit locks, an **open palm** charges that glove's **repulsor** (it glows brighter and pulses), and holding a **fist** for 1.2 seconds removes the suit.
- **Reset** or **R** clears the armor. After resetting, release the held palm before making a fresh gesture. **Esc** closes the app.
- Camera capture and inference stay on-device. The camera switches off when you return to the mannequin demo.

To choose a different camera and open it immediately:

```powershell
& .\.venv\Scripts\python.exe .\mark3\desktop.py --camera 1 --camera-only
```

The packaged executable also accepts `--camera 1 --camera-only`.

## Fit and gesture tuning

Edit `settings.json` beside the executable or desktop source, then relaunch. You can pass an alternate file with `--settings PATH`.

| Setting | Effect |
| --- | --- |
| `camera_index` | OpenCV camera index. Start at 0. |
| `camera_backend` | `auto` tries DirectShow, Media Foundation, and the OpenCV default on Windows. Set `dshow` or `msmf` to prioritize one. |
| `camera_width`, `camera_height` | Requested capture size. The preview displays the negotiated resolution. |
| `camera_mjpeg` | Try Motion JPEG first to support higher resolutions on compatible USB webcams. |
| `match_room_lighting` | Adapt the 3D armor lighting to the webcam view. Set to false to use fixed studio lighting. |
| `preview_sharpen` | Preview-only edge sharpening. Set to 0 to disable. |
| `inference_width` | Maximum input width for landmark inference. Lower it to reduce CPU use. The mirrored preview uses the capture resolution. |
| `finger_extension`, `thumb_spread` | Lower these thresholds slightly if a comfortably open palm is hard to register. |
| `min_detection_confidence`, `min_tracking_confidence` | Adjust MediaPipe detector and tracker thresholds. |
| `suit` | `full` assembles the whole suit (body parts appear only when that part of you is visible). `hands` assembles only gloves, gauntlets and helmet. Press **F** to switch while running. |
| `fist_seconds` | How long to hold a fist, after the suit locks, to take the suit off. |
| `hand_model_complexity` | `1` is the more accurate MediaPipe hand model. Use `0` on a slow computer. |
| `hold_seconds` | Required open-palm hold. Lower for a faster trigger or increase to reduce accidental starts. |
| `visibility` | Minimum MediaPipe body landmark confidence. Raise to hide uncertain armor sooner. |
| `smoothing_seconds` | Increase to damp jitter. Lower to make the armor respond faster. |
| `tracking_timeout` | Seconds to retain a last valid fit before hiding an untracked piece. |
| `helmet_coverage` | Helmet-only size adjustment. Increase slightly if the edges of your head show. |
| `armor_scale` | Overall fit multiplier around the anatomical anchors. Start at 1.0. |

`tracking.py` maps mirrored image locations into the orthographic camera view, uses MediaPipe's estimated depth for orientation, and fits the limb axes independently. Webcam depth is inferred from a single RGB camera. Extreme turns, limb overlaps, and partial visibility can affect alignment. The compositor has no per-pixel person occlusion mask. Glove geometry follows a wrist attachment and uses the tracked palm orientation when a hand mesh matches that wrist. The flexible wrist cuff bridges glove and gauntlet at their shared wrist target. All five digits use MediaPipe landmarks to articulate three armor links per digit. Wrist and finger movement is processed on-device. A hidden hand or unavailable landmarks temporarily revert to the glove's rest pose.

## Edit the model and animation

Open `MarkIII.blend` in Blender 4.5 LTS. The Outliner shows `FIT_*` rigid attachment nodes, `MOVE_*` animated assemblies, named mesh panels, and the `HINGE_VisorForehead` pivot. Select individual panels to edit the meshes, thickness, bevels, and materials. Scrub frames 1–197 or press Space to play. The timeline includes markers for the assembly phases.

`MarkIII.glb` contains the mannequin, armor meshes, materials, rigid attachment hierarchy, light-up geometry, and a single scene animation. This is a segmented rigid rig. The native viewer loads the same geometry and drives the articulated transforms from the shared timing in `choreography.py`, so assemblies can lock onto live anchors.

Regenerate the studio reflection map, both model assets, and inspection images using the downloaded portable Blender in this workspace:

```powershell
& .\.venv\Scripts\python.exe .\mark3\build_look.py
& .\.tools\blender-4.5.3-windows-x64\blender.exe -b -t 6 --python-exit-code 1 -P .\mark3\build_model.py -- --inspect
```

For hand edits in Blender, export GLB with animation mode **Scene** and disable **Split Animation by Object**. Preserve the named nodes for runtime binding. Update `choreography.py` if changing the runtime assembly timing. See `THIRD_PARTY.md` for dependency attribution.

## Verification and Windows packaging

```powershell
& .\.venv\Scripts\python.exe .\mark3\desktop.py --verify
& .\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
& .\mark3\build_windows.ps1
```

The offline check reads the exported GLB, samples all 198 points of native playback, checks locked attachments and visor closure, exercises Reset, and simulates a held palm, release, and tracking loss. The `inspection` directory contains Blender views from the front, side, and three-quarter angles, a partway helmet shot, and a render from the native viewer.

The workspace's execution session could not open a webcam. Gesture gating and fitted anchor behavior were verified using simulated inputs. Real-world palm detection, tracking quality, and end-to-end webcam compositing require a live camera check.
