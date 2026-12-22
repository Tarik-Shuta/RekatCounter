# Rakah Counter

Counts completed rakahs of a 4-rakah salah from a webcam: `0 / 4` → `4 / 4`. A pretrained
MediaPipe pose model gives body landmarks, `rakah.py` turns them into a posture (standing,
ruku, sujud, sitting) and a state machine adds 1 each time you rise out of the second sujud.
Everything runs locally on the CPU. No video is saved, nothing is sent anywhere, and it makes no sound.

## Setup

You need a webcam and [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs the
right Python and all packages for you. Works on Linux, Windows and Apple Silicon Macs (MediaPipe has no
build for Intel Macs).

```sh
git clone https://github.com/Tarik-Shuta/RekatCounter.git
cd RekatCounter
uv run python app.py
```

The first run downloads the packages, so it takes longer. The pose model is included in `models/`.

## Run

```sh
uv run python app.py                     # default webcam
uv run python app.py --camera 1          # another webcam
uv run python app.py --video prayer.mp4  # a recording (uses the video's own timestamps)
uv run pytest                            # tests
```

Keys: `R` resets the count, `Q` quits.

## If it doesn't work

- **"Could not open camera" or "The camera sent no picture"**: close every other app that uses the webcam
  (Discord, Zoom, Teams, browser tabs), then try `--camera 1` or `--camera 2`.
- **macOS / Windows**: allow camera access for your terminal in the system privacy settings, then restart it.
- **Linux, "permission denied" on `/dev/video0`**: run `sudo usermod -aG video $USER`, then log out and in.
- **"Model not found"**: your copy is older than the included model. Run `git pull`, or download
  [pose_landmarker_full.task](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task)
  into the `models/` folder.
- **`ModuleNotFoundError`**: start it with `uv run python app.py`, not plain `python app.py`.
- **`INFO: ... DestroyAccelerator` lines when it closes**: harmless MediaPipe log messages.
- **The count stays at 0**: check the camera placement below. The posture is shown under the count.

## Camera placement

- **Directly to the side** of the prayer direction, so the camera sees your profile.
- **2 to 3 metres away**, at about **hip height**.
- Your **full standing height and the whole prayer mat** must be in frame, from head above
  standing to forehead on the floor in sujud.

If shoulders, hips, knees or ankles are out of view the window says
"Move so your whole body is visible". The count is kept while you are out of view.

## Files

- `rakah.py`: posture classifier, time smoothing and the counting state machine (no OpenCV/MediaPipe).
- `app.py`: camera, pose model and window.
- `test_rakah.py`: tests (the reference-image tests need the model file).
