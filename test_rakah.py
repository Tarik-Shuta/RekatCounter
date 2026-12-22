import time
from pathlib import Path

import pytest

import rakah
from rakah import RUKU, SITTING, STANDING, SUJUD, UNKNOWN

FPS = 30


class Feeder:
    """Feeds (posture, seconds) segments into a counter at FPS and records when the count changes."""

    def __init__(self):
        self.c, self.t, self.counted_after = rakah.RakahCounter(), 0.0, []

    def run(self, *segments):
        for posture, secs in segments:
            for _ in range(max(1, round(secs * FPS))):
                before = self.c.count
                self.c.update(posture, self.t)
                if self.c.count != before:
                    self.counted_after.append(posture)
                self.t += 1 / FPS
        return self.c.count


def rakah_until_second_sujud():
    # transition UNKNOWN frames and a too-short i'tidal included
    return [(STANDING, 2), (UNKNOWN, 0.2), (RUKU, 1.5), (STANDING, 0.2), (UNKNOWN, 0.3),
            (SUJUD, 2), (SITTING, 1), (SUJUD, 2), (UNKNOWN, 0.2)]


def test_full_four_rakah_prayer():
    f = Feeder()
    counts = []
    for after in (STANDING, SITTING, STANDING, SITTING):
        f.run(*rakah_until_second_sujud())
        assert f.c.count == len(counts), "must not count before rising from the second sujud"
        f.run((after, 0.5))
        counts.append(f.c.count)
        if after == SITTING:
            f.run((SITTING, 5), (UNKNOWN, 0.3))  # tashahhud
    assert counts == [1, 2, 3, 4]
    assert f.counted_after == [STANDING, SITTING, STANDING, SITTING]
    assert f.c.state == rakah.DONE


@pytest.mark.parametrize("secs", [0.5, 10, 120])
def test_sitting_after_rakah_two_adds_nothing(secs):
    f = Feeder()
    f.run(*rakah_until_second_sujud(), (STANDING, 1), *rakah_until_second_sujud(), (SITTING, 1))
    assert f.c.count == 2
    assert f.run((SITTING, secs), (UNKNOWN, 0.5), (SITTING, secs)) == 2


def test_long_sujud_with_unknown_gaps_is_one_sujud():
    f = Feeder()
    f.run((STANDING, 1), (RUKU, 1))
    # long gaps (>1 s) restart the timing but the confirmed posture stays SUJUD
    f.run((SUJUD, 1), (UNKNOWN, 0.5), (SUJUD, 1), (UNKNOWN, 2), (SUJUD, 1), (UNKNOWN, 0.1), (SUJUD, 1))
    assert f.c.state == rakah.FIRST_SUJUD
    assert f.run((STANDING, 1)) == 0
    assert f.c.warning == "only one sujud seen"


def test_single_sujud_from_standing_adds_nothing():
    f = Feeder()
    assert f.run((STANDING, 2), (SUJUD, 2), (STANDING, 2), (SITTING, 2), (STANDING, 2)) == 0
    assert f.c.warning == "ruku not seen"


def test_one_frame_wrong_postures_change_nothing():
    f = Feeder()
    noise = lambda p: [(p, 1), (SUJUD, 1 / FPS), (p, 1), (SITTING, 1 / FPS), (p, 1), (RUKU, 1 / FPS), (p, 1)]
    f.run(*noise(STANDING))
    assert f.c.state == rakah.QIYAM
    f.run((RUKU, 1), (SUJUD, 1), (SITTING, 1 / FPS), (SUJUD, 1), (STANDING, 1 / FPS), (SUJUD, 1))
    assert f.c.state == rakah.FIRST_SUJUD and f.c.count == 0
    f.run((SITTING, 1), (SUJUD, 1 / FPS), (STANDING, 1 / FPS), (SITTING, 1))
    assert f.c.state == rakah.BETWEEN_SUJUDS and f.c.count == 0


def test_extra_sujuds_after_four_stay_at_four():
    f = Feeder()
    for after in (STANDING, SITTING, STANDING, SITTING):
        f.run(*rakah_until_second_sujud(), (after, 1))
    assert f.c.count == 4
    # sujud as-sahw, then everything else
    f.run((SUJUD, 2), (SITTING, 1), (SUJUD, 2), (SITTING, 2), *rakah_until_second_sujud(), (STANDING, 2))
    assert f.c.count == 4


def test_reset_then_count_again():
    f = Feeder()
    f.run(*rakah_until_second_sujud(), (STANDING, 1), *rakah_until_second_sujud())
    assert f.c.count == 1
    f.c.reset()
    assert (f.c.count, f.c.state, f.c.warning) == (0, rakah.WAIT_STANDING, None)
    assert f.run((STANDING, 1), *rakah_until_second_sujud(), (SITTING, 1)) == 1


def test_stop_ends_camera_thread():
    app = pytest.importorskip("app")

    class Camera:
        def read(self):
            time.sleep(0.03)
            return True, "frame"

    source = app.LatestFrame(Camera())
    assert source.read() == (True, "frame")
    source.stop()  # called while the thread is inside read()
    assert not source.thread.is_alive()


# --- 8: reference image crops through the real pose model ---

ROOT = Path(__file__).parent
IMAGE, MODEL = ROOT / "assets" / "salah_positions.webp", ROOT / "models" / "pose_landmarker_full.task"
CROPS = [((47, 51, 247, 240), STANDING), ((305, 51, 247, 240), STANDING), ((562, 51, 256, 240), RUKU),
         ((193, 308, 248, 241), SUJUD), ((450, 310, 252, 240), SITTING)]


@pytest.fixture(scope="module")
def landmarker():
    if not (IMAGE.is_file() and MODEL.is_file()):
        pytest.skip("reference image or model missing")
    mp = pytest.importorskip("mediapipe")
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=1)
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as lm:
        yield mp, lm


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("box,expected", CROPS)
def test_reference_crops(landmarker, box, expected, mirror):
    import cv2
    mp, lm = landmarker
    x, y, w, h = box
    crop = cv2.imread(str(IMAGE))[y:y + h, x:x + w]
    if mirror:
        crop = cv2.flip(crop, 1)
    # enlarge and pad: the model expects a person that is not tiny and not touching the edges
    crop = cv2.copyMakeBorder(cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC),
                              60, 60, 60, 60, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    result = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    assert result.pose_landmarks, "no pose found"
    assert rakah.classify(result.pose_landmarks[0], crop.shape[1], crop.shape[0]) == expected
