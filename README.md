# Rakah Counter

Counts completed rakahs of a 4-rakah salah from a webcam: `0 / 4` → `4 / 4`. A pretrained
MediaPipe pose model gives body landmarks, `rakah.py` turns them into a posture (standing,
ruku, sujud, sitting) and a state machine adds 1 each time you rise out of the second sujud.
Everything runs locally on the CPU. No video is saved, nothing is sent anywhere, and it makes no sound.

## Setup

```sh
uv sync
mkdir -p models
curl -L -o models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

## Run

```sh
uv run python app.py                     # webcam /dev/video0
uv run python app.py --camera 1          # another webcam
uv run python app.py --video prayer.mp4  # a recording (uses the video's own timestamps)
uv run pytest                            # tests
```

Keys: `R` resets the count, `Q` quits.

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
