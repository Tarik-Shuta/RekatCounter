"""Posture classifier, time smoother and rakah state machine. No OpenCV or MediaPipe here."""
import math

STANDING, RUKU, SUJUD, SITTING, UNKNOWN = "STANDING", "RUKU", "SUJUD", "SITTING", "UNKNOWN"

# MediaPipe pose landmark indices: (shoulder, hip, knee, ankle) per side.
LEFT, RIGHT = (11, 23, 25, 27), (12, 24, 26, 28)
MIN_VISIBILITY = 0.5

HOLD_S = 0.4  # a posture must hold this long to be confirmed
GAP_S = 1.0   # an UNKNOWN gap longer than this restarts the timing
TARGET = 4


def _angle_at(a, b, c):
    """Angle ABC in degrees."""
    v1, v2 = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
    n = math.hypot(*v1) * math.hypot(*v2)
    if n == 0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / n))))


def measure(landmarks, width, height):
    """Pick the more visible side and return its geometry, or None if the body is not visible.

    landmarks: sequence of objects with normalized .x, .y and .visibility (MediaPipe's own type works).
    """
    side = max((LEFT, RIGHT), key=lambda s: sum(landmarks[i].visibility for i in s))
    if min(landmarks[i].visibility for i in side) < MIN_VISIBILITY:
        return None
    # Pixels, not normalized coords: normalized coords distort angles on a non-square frame.
    sh, hip, knee, ank = [(landmarks[i].x * width, landmarks[i].y * height) for i in side]
    torso_len = math.hypot(sh[0] - hip[0], sh[1] - hip[1]) or 1.0
    floor_y = max(knee[1], ank[1])  # image y grows downward; lowest leg point ~ the floor
    return {
        # hip->shoulder from straight up: 0 upright, 90 horizontal, >90 shoulders below hips
        "torso": math.degrees(math.atan2(abs(sh[0] - hip[0]), hip[1] - sh[1])),
        "knee": _angle_at(hip, knee, ank),
        # heights above the floor, in torso lengths, so they don't depend on distance to camera
        "shoulder_h": (floor_y - sh[1]) / torso_len,
        "hip_h": (floor_y - hip[1]) / torso_len,
    }


def classify_measures(m):
    if m is None:
        return UNKNOWN
    t, k = m["torso"], m["knee"]
    if t < 30 and k > 150:
        return STANDING
    if 55 <= t <= 115 and k > 140:
        return RUKU
    if t > 100 and k < 120 and m["shoulder_h"] < 0.6:
        return SUJUD
    if t < 40 and k < 90 and m["hip_h"] < 0.6:
        return SITTING
    return UNKNOWN


def classify(landmarks, width, height):
    return classify_measures(measure(landmarks, width, height))


class Smoother:
    """Turns per-frame postures into confirmed postures, using time (seconds), not frame counts."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.confirmed = None
        self.candidate = None
        self.since = self.last_seen = 0.0

    def update(self, posture, t):
        """Return the posture when it becomes newly confirmed, else None."""
        if posture == UNKNOWN:
            if self.candidate is not None and t - self.last_seen > GAP_S:
                self.candidate = None
            return None
        if posture != self.candidate:
            self.candidate, self.since = posture, t
        self.last_seen = t
        if self.candidate != self.confirmed and t - self.since >= HOLD_S:
            self.confirmed = self.candidate
            return self.confirmed
        return None


WAIT_STANDING, QIYAM, RUKU_DONE, FIRST_SUJUD, BETWEEN_SUJUDS, SECOND_SUJUD, DONE = (
    "WAIT_STANDING", "QIYAM", "RUKU_DONE", "FIRST_SUJUD", "BETWEEN_SUJUDS", "SECOND_SUJUD", "DONE")

# (state, confirmed posture) -> (next state, adds a rakah, warning)
TRANSITIONS = {
    (WAIT_STANDING, STANDING): (QIYAM, False, None),
    (QIYAM, RUKU): (RUKU_DONE, False, None),
    (QIYAM, SUJUD): (WAIT_STANDING, False, "ruku not seen"),
    (RUKU_DONE, SUJUD): (FIRST_SUJUD, False, None),
    (FIRST_SUJUD, SITTING): (BETWEEN_SUJUDS, False, None),
    (FIRST_SUJUD, STANDING): (QIYAM, False, "only one sujud seen"),
    (BETWEEN_SUJUDS, SUJUD): (SECOND_SUJUD, False, None),
    (BETWEEN_SUJUDS, STANDING): (QIYAM, False, "only one sujud seen"),
    (SECOND_SUJUD, STANDING): (QIYAM, True, None),
    (SECOND_SUJUD, SITTING): (WAIT_STANDING, True, None),
}


class RakahCounter:
    def __init__(self):
        self.smoother = Smoother()
        self.reset()

    def reset(self):
        self.smoother.reset()
        self.state, self.count, self.warning = WAIT_STANDING, 0, None

    def update(self, posture, t):
        """Feed one frame's posture at time t (seconds). Returns the count."""
        confirmed = self.smoother.update(posture, t)
        if confirmed is not None and self.state != DONE:
            nxt = TRANSITIONS.get((self.state, confirmed))
            if nxt:
                self.state, counted, warning = nxt
                if warning or counted:
                    self.warning = warning
                if counted:
                    self.count += 1
                    if self.count >= TARGET:
                        self.state = DONE
        return self.count
