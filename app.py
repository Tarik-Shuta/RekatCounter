"""Camera + window for the rakah counter. Usage: python app.py [--video file.mp4]"""
import argparse
import contextlib
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import mediapipe as mp

import rakah

MODEL = Path(__file__).parent / "models" / "pose_landmarker_full.task"
CONNECTIONS = [(c.start, c.end) for c in mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS]
WINDOW = "Rakah Counter"
FRAME_TIMEOUT_S = 15  # longer than OpenCV's own 10 s V4L2 timeout

if sys.platform == "linux":
    # OpenCV's bundled Qt only has the X11 plugin; without this it complains on Wayland
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")


@contextlib.contextmanager
def quiet_native_stderr():
    """Hides MediaPipe's C++ startup log spam, which ignores the log-level settings."""
    sys.stderr.flush()
    saved, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(null)


class LatestFrame:
    """Reads the webcam on a thread and keeps only the newest frame, so lag never builds up."""

    def __init__(self, cap):
        self.cap, self.frame, self.ok = cap, None, True
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        # cap.read() on the thread must finish before cap.release(): VideoCapture isn't thread-safe
        with self.cond:
            self.ok = False
        self.thread.join(timeout=2)

    def _run(self):
        while self.ok:
            ok, frame = self.cap.read()
            with self.cond:
                self.ok, self.frame = self.ok and ok, frame  # never undo stop()
                self.cond.notify()

    def read(self):
        with self.cond:
            self.cond.wait_for(lambda: self.frame is not None or not self.ok, timeout=FRAME_TIMEOUT_S)
            frame, self.frame = self.frame, None
            return frame is not None, frame


def draw(frame, landmarks, counter, posture, body_visible):
    h, w = frame.shape[:2]
    if landmarks:
        pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]
        for a, b in CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 220, 0), 2)

    def text(s, org, scale, color, thick):
        # dark box behind the text so it reads on any background
        (tw, th), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        pad = max(6, th // 6)
        cv2.rectangle(frame, (org[0] - pad, org[1] - th - pad), (org[0] + tw + pad, org[1] + base + pad), (0, 0, 0), -1)
        cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    big = h / 120  # counter about 1/4 of the frame height, readable from 3 m
    text(f"{counter.count} / {rakah.TARGET}", (30, int(h * 0.3)), big, (255, 255, 255), max(4, int(big * 3)))
    small = h / 900
    text(posture, (30, int(h * 0.42)), small * 1.5, (255, 255, 0), 2)
    msg, color = None, (0, 200, 255)
    if counter.state == rakah.DONE:
        msg, color = "Four rakahs complete", (0, 255, 0)
    elif not body_visible:
        msg = "Move so your whole body is visible"
    elif counter.warning:
        msg = f"Warning: {counter.warning}"
    if msg:
        text(msg, (20, h - 30), small * 1.5, color, 3)
    text("R reset  Q quit", (w - int(260 * small), 30), small * 0.8, (200, 200, 200), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", help="video file to use instead of the webcam")
    ap.add_argument("--camera", type=int, default=0, help="webcam number (default 0, try 1 or 2 if it is the wrong camera)")
    args = ap.parse_args()

    if not MODEL.is_file():
        sys.exit(f"Model not found: {MODEL}\nRun `git pull`, or download it as described in the README.")
    try:
        with quiet_native_stderr():
            landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL),
                                                  delegate=mp.tasks.BaseOptions.Delegate.CPU),
                running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1))
    except Exception as e:
        sys.exit(f"Could not load the pose model {MODEL}: {e}")

    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            sys.exit(f"Could not open video: {args.video}")
        source = cap
    else:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2 if sys.platform == "linux" else cv2.CAP_ANY)
        if not cap.isOpened():
            sys.exit(f"Could not open camera {args.camera}. Close other apps that use it (Discord, Zoom, a browser tab), "
                     "allow camera access for your terminal, or try another one with --camera 1.")
        source = LatestFrame(cap)

    counter, camera_failed = rakah.RakahCounter(), False
    start, last_ms = time.monotonic(), -1
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    with landmarker:
        while True:
            ok, frame = source.read()
            if not ok:
                camera_failed = not args.video
                break
            # The video's own timestamps for files, the clock for the webcam.
            ms = int(cap.get(cv2.CAP_PROP_POS_MSEC)) if args.video else int((time.monotonic() - start) * 1000)
            ms = max(ms, last_ms + 1)  # detect_for_video needs strictly increasing timestamps
            last_ms = ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
            landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
            m = rakah.measure(landmarks, frame.shape[1], frame.shape[0]) if landmarks else None
            posture = rakah.classify_measures(m)
            counter.update(posture, ms / 1000)

            draw(frame, landmarks, counter, posture, m is not None)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("r"), ord("R")):
                counter.reset()

    if args.video:
        print(f"Final count: {counter.count} / {rakah.TARGET}")
    else:
        source.stop()
    cap.release()
    cv2.destroyAllWindows()
    if camera_failed:
        sys.exit("The camera sent no picture. Close other apps that use it, or try another one with --camera 1.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
