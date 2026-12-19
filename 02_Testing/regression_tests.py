"""Implementation checks on synthetic frames (not a replacement for the 20-video evaluation).

From the project root:  python3 -m unittest discover -s 02_Testing -p regression_tests.py -v
"""
import builtins
import csv
import json
import os
import shutil
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.dont_write_bytecode = True
TESTING = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTING.parent / '01_Source_Code'))
import Invisibility_Cloak as app

H, W = 480, 640
BLUE, RED = (200, 70, 20), (20, 20, 200)          # BGR


def room(seed=1):
    """A textured, mostly grey room, so that no background colour matches by accident."""
    rng = np.random.default_rng(seed)
    gray = np.full((H, W), 120, np.uint8)
    for _ in range(260):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        w, h = int(rng.integers(8, 45)), int(rng.integers(8, 45))
        cv2.rectangle(gray, (x, y), (x + w, y + h), int(rng.integers(50, 190)), -1)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def put(image, box, colour=BLUE):
    out = image.copy()
    x, y, w, h = box
    out[y:y + h, x:x + w] = colour
    return out


def brighter(image, amount):
    return np.clip(image.astype(np.int16) + amount, 0, 255).astype(np.uint8)


def covered(alpha, box):
    x, y, w, h = box
    return float((alpha[y:y + h, x:x + w] >= .5).mean())


CENTRE = (270, 190, 100, 100)                     # cloth over the centre square


def hsv_colour(hue):
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[[hue, 220, 200]]]), cv2.COLOR_HSV2BGR)[0, 0])


class ColourMask(unittest.TestCase):
    def test_selects_the_sampled_colour_only(self):
        mask = app.colour_mask(put(room(), CENTRE), app.sample_hue(put(room(), CENTRE)))
        self.assertEqual(covered(mask / 255, CENTRE), 1.0)
        self.assertEqual(int(mask.sum() // 255), 100 * 100)

    def test_red_hue_wraps_around(self):
        hsv = np.zeros((10, 30, 3), np.uint8)
        hsv[:] = (0, 200, 200)
        hsv[:, :10, 0] = 175
        hsv[:, 10:20, 0] = 5
        hsv[:, 20:, 0] = 90
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        for hue in (0, 178, 3):
            mask = app.colour_mask(frame, hue)
            self.assertTrue(mask[:, :20].all(), hue)
            self.assertFalse(mask[:, 20:].any(), hue)


class SupportedColours(unittest.TestCase):
    def test_calibration_accepts_red_blue_and_yellow_only(self):
        for hue, name in ((0, 'Red'), (173, 'Red'), (22, 'Yellow'), (27, 'Yellow'), (108, 'Blue'), (113, 'Blue'),
                          (8, None), (60, None), (90, None), (147, None)):
            self.assertEqual(app.colour_name(hue), name, hue)

    def test_each_supported_colour_is_removed_by_the_cloak(self):
        for hue in (173, 22, 110):
            frame = put(room(), CENTRE, hsv_colour(hue))
            alpha = app.cloak_alpha(frame, app.sample_hue(frame), deque(maxlen=2), room())
            self.assertGreater(covered(alpha, CENTRE), .99, hue)
            self.assertLess(float(alpha.mean()), .05, hue)


class SameColourBackground(unittest.TestCase):
    def setUp(self):
        self.large = (430, 20, 190, 190)          # larger than the cloth
        self.empty = put(room(), self.large)
        self.frame = put(self.empty, CENTRE)

    def test_scenery_in_the_empty_room_stays_visible(self):
        alpha = app.cloak_alpha(self.frame, app.sample_hue(self.frame), deque(maxlen=2), self.empty)
        self.assertGreater(covered(alpha, CENTRE), .99)
        self.assertEqual(covered(alpha, self.large), 0)

    def test_without_a_background_the_original_largest_object_rule_applies(self):
        alpha = app.cloak_alpha(self.frame, app.sample_hue(self.frame), deque(maxlen=2))
        self.assertGreater(covered(alpha, self.large), .99)

    def test_person_and_clone_functions_do_not_use_the_suppression(self):
        with mock.patch.object(app, 'remove_background_colour', side_effect=AssertionError):
            app.foreground(self.frame, self.empty)
            app.render_clones(self.frame, np.zeros((H, W), np.float32), [], 0, self.empty)


class LiveLoop(unittest.TestCase):
    """Runs main() with a scripted camera, clock and keyboard; no window or webcam is used."""

    def run_app(self, scenes, keys, person=None, seconds=0.1):
        state = {'i': -1}
        log = []
        total = max(keys)
        test = self

        class Camera:
            def __init__(self, *_): pass
            def isOpened(self): return True
            def release(self): pass
            def get(self, _): return 20
            def read(self):
                state['i'] += 1
                if state['i'] > total: return False, None
                first = max(k for k in scenes if k <= state['i'])
                return True, cv2.flip(scenes[first], 1)      # main() mirrors it back

        real_text, real_show = cv2.putText, cv2.imshow

        def put_text(image, text, origin, *args):
            if origin == (8, 22): test.status = text
            return real_text(image, text, origin, *args)

        def show(_, image):
            log.append((test.status, image.copy()))

        def person_prob(frame):
            return person(state['i']) if person else np.zeros(frame.shape[:2], np.float32)

        with mock.patch.object(cv2, 'VideoCapture', Camera), mock.patch.object(cv2, 'imshow', show), \
             mock.patch.object(cv2, 'putText', put_text), mock.patch.object(cv2, 'destroyAllWindows', lambda: None), \
             mock.patch.object(cv2, 'waitKey', lambda _: ord(keys.get(state['i'], '\0'))), \
             mock.patch.object(app.time, 'monotonic', lambda: 1000 + state['i'] * seconds), \
             mock.patch.object(app, 'person_prob', person_prob), mock.patch.object(builtins, 'input', lambda _: 'y'), \
             mock.patch.object(builtins, 'print', lambda *a: None):
            app.main()
        return log

    @staticmethod
    def plain(image):
        """The picture below the status bar, ignoring the orange sampling square."""
        out = image.copy()
        out[H//2 - 14:H//2 + 15, W//2 - 14:W//2 + 15] = 0
        return out[70:]

    def body(self, log, i):
        return self.plain(log[i][1])

    # one person at the left, later at the right; frames are 0.1 s apart
    LEFT, RIGHT = (60, 100, 120, 320), (420, 100, 120, 320)
    SHIRT = (40, 90, 150)

    def walk(self, keys, light=0):
        """B at frame 1; the person is on the left from 60, on the right from 90, gone from 100."""
        empty = room()
        boxes = lambda i: self.LEFT if 60 <= i < 90 else self.RIGHT if 90 <= i < 100 else None

        def person(i):
            mask = np.zeros((H, W), np.float32)
            if boxes(i):
                x, y, w, h = boxes(i)
                mask[y:y + h, x:x + w] = 1
            return mask

        later = brighter(empty, light)
        scenes = {0: empty, 55: later, 60: put(later, self.LEFT, self.SHIRT),
                  90: put(later, self.RIGHT, self.SHIRT), 100: later}
        return self.run_app(scenes, {1: 'b', 56: '3', **keys}, person), later

    def strength(self, log, i, empty, box):
        """How visible the person's copy is inside box: 1 = fully, 0 = gone."""
        x, y, w, h = box
        inside = np.s_[y + 20:y + h - 20, x + 20:x + w - 20]
        difference = log[i][1][inside].astype(float) - empty[inside]
        return float(difference.sum() / (np.float32(self.SHIRT) - empty[inside]).sum())

    def test_clones_are_created_fade_and_expire(self):
        # copies are made at frame 76 (left, 2 s after pressing 3) and frame 96 (right)
        log, empty = self.walk({260: 'q'})
        self.assertIn('Clones: 0', log[75][0])
        self.assertIn('Clones: 1', log[80][0])
        self.assertIn('Clones: 2', log[98][0])
        self.assertAlmostEqual(self.strength(log, 98, empty, self.RIGHT), 1, delta=.03)  # live person
        self.assertAlmostEqual(self.strength(log, 104, empty, self.LEFT), 1, delta=.03)  # 2.8 s old
        self.assertAlmostEqual(self.strength(log, 141, empty, self.LEFT), .5, delta=.05)  # 6.5 s old
        self.assertIn('Clones: 1', log[180][0])                    # first expired at 10 s
        self.assertAlmostEqual(self.strength(log, 180, empty, self.LEFT), 0, delta=.02)
        self.assertGreater(self.strength(log, 180, empty, self.RIGHT), .15)
        self.assertIn('Clones: 0', log[200][0])
        self.assertAlmostEqual(self.strength(log, 200, empty, self.RIGHT), 0, delta=.02)

    def test_c_key_and_mode_switching_clear_clones(self):
        for keys in ({105: 'c'}, {105: '1', 106: '3'}, {105: 'b'}):
            log, empty = self.walk({**keys, 170: 'q'})
            self.assertIn('Clones: 2', log[104][0])
            last = 165                                             # after any recapture has finished
            self.assertIn('Clones: 0', log[last][0], keys)
            self.assertAlmostEqual(self.strength(log, last, empty, self.LEFT), 0, delta=.02)

    def test_brightness_change_keeps_status_and_clones(self):
        log, empty = self.walk({125: 'q'}, light=45)
        for i, status in ((59, 'Clones: 0'), (80, 'Clones: 1'), (104, 'Clones: 2'), (124, 'Clones: 2')):
            self.assertIn(status, log[i][0], i)
        self.assertFalse(any('Lighting' in status for status, _ in log))
        self.assertAlmostEqual(self.strength(log, 104, empty, self.LEFT), 1, delta=.05)
        self.assertAlmostEqual(self.strength(log, 104, empty, self.RIGHT), 1, delta=.05)

    def test_cloak_calibration_and_unsupported_colour(self):
        empty = room()
        blue = put(empty, CENTRE)
        scenes = {0: empty, 60: blue, 90: put(empty, CENTRE, hsv_colour(60)), 130: blue}
        log = self.run_app(scenes, {1: 'b', 62: 't', 63: '2', 92: 't', 165: 'q'})
        inside = np.s_[200:280, 280:360]
        self.assertIn('Blue selected', log[70][0])
        self.assertLess(np.abs(log[88][1][inside].astype(int) - empty[inside]).mean(), 3)
        self.assertIn('Unsupported', log[100][0])
        self.assertIn('Blue (hue', log[160][0])                    # previous colour kept
        self.assertLess(np.abs(log[160][1][inside].astype(int) - empty[inside]).mean(), 3)

    def test_snapshot_recording_mask_and_clear_keys(self):
        cloth = put(room(), CENTRE)
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as temp:
            os.chdir(temp)                        # S, R and V write to the current folder
            try:
                log = self.run_app({0: cloth}, {3: 's', 4: 'r', 8: 'r', 9: 'v', 13: 'v', 14: 'm', 16: 'm', 18: 'c', 20: 'q'})
                names = sorted(p.name for p in Path(temp).iterdir())
            finally:
                os.chdir(here)
        self.assertEqual(len(log), 21)                # frames 0 to 20, then Q
        for part in ('_frame.png', '_mask.png', 'Effect_', 'Video_'):
            self.assertTrue(any(part in n for n in names), part)

    def test_normal_mode_shows_the_live_frame(self):
        empty = room()
        log = self.run_app({0: empty}, {5: 'q'})
        self.assertEqual(log[3][0], 'Normal')


class Startup(unittest.TestCase):
    def test_model_loads_and_runs(self):
        self.assertIsNotNone(app.person_prob)
        probability = app.person_prob(room())
        self.assertEqual(probability.shape, (H, W))
        self.assertTrue(0 <= probability.min() and probability.max() <= 1)


class TestingScripts(unittest.TestCase):
    """Runs the whole batch pipeline in a temporary copy with 20 tiny synthetic clips."""

    def test_output_folders_are_created(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copy(TESTING / 'Testing_20' / 'testing.py', root)
            namespace = {'__file__': str(root / 'testing.py'), '__name__': 'isolated_testing'}
            path_before = list(sys.path)
            exec(compile((root / 'testing.py').read_text(), str(root / 'testing.py'), 'exec'), namespace)
            sys.path[:] = path_before
            (root / 'videos').mkdir()             # inputs only; no output folder exists
            frame = put(room(), CENTRE)
            with (root / 'settings.csv').open('w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(['video', 'color', 'lighting', 'hue'])
                for name in namespace['IDS']:
                    out = cv2.VideoWriter(str(root / 'videos' / (name + '.mp4')),
                                          cv2.VideoWriter_fourcc(*'mp4v'), 10, (W, H))
                    for _ in range(3): out.write(frame)
                    out.release()
                    writer.writerow([name, 'Blue', 'Normal', app.sample_hue(frame)])
            with mock.patch.object(builtins, 'print', lambda *a: None):
                namespace['extract']()
                for name in namespace['IDS']:     # synthetic stand-in for a LabelMe file
                    x, y, w, h = CENTRE
                    (root / 'frames' / (name + '.json')).write_text(json.dumps({
                        'imageHeight': H, 'imageWidth': W, 'imagePath': name + '.png',
                        'shapes': [{'label': 'cloth', 'shape_type': 'polygon',
                                    'points': [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]}]}))
                for folder in ('ground_truth', 'predicted', 'results'):
                    self.assertFalse((root / folder).exists(), folder)
                namespace['ground_truth']()
                namespace['predict']()
                namespace['evaluate']()
            for folder, count in (('frames', 40), ('ground_truth', 20), ('predicted', 20), ('results', 1)):
                self.assertEqual(len(list((root / folder).iterdir())), count, folder)


if __name__ == '__main__':
    unittest.main()
