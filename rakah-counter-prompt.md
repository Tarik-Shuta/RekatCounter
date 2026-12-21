# Build: Rakah Counter (Python, OpenCV + MediaPipe)

Build a desktop program that watches one person pray through a webcam and counts completed rakahs of a 4-rakah salah: 0 → 1 → 2 → 3 → 4, then stops. Build it in a new folder, `/home/tarik/Claude/rakah-counter/`.

The approach is fixed: a pretrained pose model gives body landmarks, simple geometry turns them into a posture, and a state machine counts. Do not train a model. Do not detect the hands, the recitation, or which prayer it is.

## The prayer, as the camera sees it

One rakah is this sequence:

1. **Qiyam**: standing upright. Hands may be folded or at the sides; ignore the arms.
2. **Ruku**: bowing, legs straight, back about horizontal, hands on knees.
3. **I'tidal**: standing upright again, often very briefly.
4. **First sujud**: prostration, with knees, hands and forehead on the floor and hips above the shoulders.
5. **Jalsa**: a short sit between the two prostrations.
6. **Second sujud**: prostration again.

What happens after the second sujud depends on the rakah:

| Rakah | After the second sujud |
|---|---|
| 1 and 3 | Stands up for the next rakah, sometimes after a very short sit |
| 2 | Sits for the first tashahhud, then stands |
| 4 | Sits for the final tashahhud, then turns the head right and left (tasleem) to finish |

**The counting rule:** add 1 when the person rises out of the second sujud, into either sitting or standing. Never count on standing alone, since a person stands twice per rakah and sits after rakah 2. Never count on a single sujud.

## Reference image

`/home/tarik/Claude/Positions-in-Salah-Source-Nazish-and-Kalra-2018.webp` (850x572) shows the postures from the side. Look at it before writing the classifier. Crop boxes as x, y, width, height:

| Crop | Expected posture |
|---|---|
| 47, 51, 247, 240 | STANDING (hands folded) |
| 305, 51, 247, 240 | STANDING (arms down) |
| 562, 51, 256, 240 | RUKU |
| 193, 308, 248, 241 | SUJUD |
| 450, 310, 252, 240 | SITTING |

## Setup

- Fedora Linux on Wayland, AMD integrated graphics, webcam at `/dev/video0`. Run inference on the CPU.
- Use `uv` with a project virtual environment. Choose a Python version that MediaPipe actually installs and imports on. The system Python is 3.15, so do not assume it works.
- Install `mediapipe`. It already depends on `opencv-contrib-python`, so do not also install `opencv-python`; the two conflict.
- Use the MediaPipe Tasks `PoseLandmarker` in `VIDEO` mode with `num_poses=1`, not the old `mp.solutions` API. Check the current docs before writing the code.
- Model: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task (about 9 MB, Google's official bucket). You may download this file and install the packages above.

## Step 1: prove the pose model works before building on it

Run the model on the five crops in `IMAGE` mode, enlarging them first if needed. Save copies with the skeleton drawn on, look at them yourself, and print the angles.

Sujud is the main risk: the body is folded, the head is down, and pose models are mostly trained on upright people. If sujud fails, try the `heavy` version of the same model. If that fails too, stop and show me the results before choosing another approach.

## Step 2: classify the posture

Write a pure function from landmarks to `STANDING`, `RUKU`, `SUJUD`, `SITTING` or `UNKNOWN`.

- Convert landmarks to pixel coordinates before computing angles. Normalized coordinates distort angles on a non-square frame.
- Use whichever side of the body (left or right) has the higher total visibility for shoulder, hip, knee and ankle. It must work with the person facing left or right.
- **Torso angle:** the hip-to-shoulder line measured from straight up. 0° is upright, 90° is horizontal, above 90° means the shoulders are below the hips.
- **Knee angle:** hip-knee-ankle. 180° is a straight leg.

Starting thresholds, to be tuned on real measurements:

| Posture | Torso angle | Knee angle | Also |
|---|---|---|---|
| STANDING | under 30° | over 150° | |
| RUKU | 55° to 115° | over 140° | |
| SUJUD | over 100° | under 120° | shoulders near floor level |
| SITTING | under 40° | under 90° | hips close to ankle height |

Ruku and sujud are the pair most often confused in published work, so the knee angle and the shoulder height must separate them. Measure "near the floor" relative to the person's own body size, never in fixed pixels.

Anything between postures, or with low landmark visibility, is `UNKNOWN`. Do not force a guess.

## Step 3: smooth over time

Confirm a posture only after it has held for about 0.4 seconds, measured in time and not frames. Short `UNKNOWN` gaps neither confirm nor cancel it; a gap over 1 second restarts the timing. If the person disappears, keep the count and the current state.

## Step 4: count with a state machine

It receives confirmed postures only. Any posture not listed leaves the state unchanged.

| State | Confirmed posture | Result |
|---|---|---|
| WAIT_STANDING (start) | STANDING | QIYAM |
| QIYAM | RUKU | RUKU_DONE |
| QIYAM | SUJUD | WAIT_STANDING, warn "ruku not seen" |
| RUKU_DONE | SUJUD | FIRST_SUJUD |
| FIRST_SUJUD | SITTING | BETWEEN_SUJUDS |
| FIRST_SUJUD | STANDING | QIYAM, warn "only one sujud seen" |
| BETWEEN_SUJUDS | SUJUD | SECOND_SUJUD |
| BETWEEN_SUJUDS | STANDING | QIYAM, warn "only one sujud seen" |
| SECOND_SUJUD | STANDING | count + 1, then QIYAM |
| SECOND_SUJUD | SITTING | count + 1, then WAIT_STANDING |

When the count reaches 4, go to DONE instead and ignore everything until reset. This also keeps extra prostrations at the end (sujud as-sahw) from being counted.

Why it is built this way:

- Standing must be confirmed before a ruku is accepted, because pushing up from the floor can briefly look like a bow.
- I'tidal is not required, because it can be too short to confirm.
- A lone sujud straight from qiyam (sajdat at-tilawah) correctly adds nothing.
- Flicker or lost tracking during one long sujud must not look like two. Only a confirmed sit separates them.

## Step 5: the window

Show the live camera with the skeleton, a very large `2 / 4` counter readable from 3 metres, the current posture, and any warning. At 4, show that four rakahs are complete. If the shoulders, hips, knees or ankles are not visible, show "Move so your whole body is visible".

Keys: `R` resets, `Q` quits. No sounds, because it is used during prayer. Keep everything local: save no video and send nothing over the network while running.

Accept `--video path/to/file.mp4` in place of the webcam so I can test recordings. Use the video's own timestamps there, not the clock. Always process the newest webcam frame so lag does not build up. Give a clear error if the camera, video or model cannot be opened.

## Tests

Keep the counter independent of OpenCV and MediaPipe so it can be tested with posture and timestamp sequences alone. Cover:

1. A full 4-rakah prayer gives exactly 1, 2, 3, 4, each at the rise from the second sujud.
2. Sitting after rakah 2, for any length, does not add a count.
3. A long sujud with `UNKNOWN` gaps counts as one sujud.
4. A single sujud from standing adds nothing.
5. One-frame wrong postures change nothing.
6. Extra sujuds after 4 leave it at 4.
7. Reset returns to 0 and counting works again.
8. The five reference crops classify correctly, and so do their mirror images.

## Finishing

Keep it small: one file for the counter logic, one for the camera and window, one for tests, and a short README. The README should cover how to run it and where to put the camera: directly to the side, 2 to 3 metres away, about hip height, with the full standing height and the whole prayer mat in frame.

Run the tests and open the program to check it. Then ask me to record one full 4-rakah prayer from the side, and tune the thresholds on that recording. Tell me plainly what you tested and what you could not. Do not claim it is accurate on real prayers until it has been run on one.
