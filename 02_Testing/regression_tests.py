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


def shifted(image, dx, dy):
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REFLECT)


def brighter(image, amount):
    return np.clip(image.astype(np.int16) + amount, 0, 255).astype(np.uint8)


def covered(alpha, box):
    x, y, w, h = box
    return float((alpha[y:y + h, x:x + w] >= .5).mean())


CENTRE = (270, 190, 100, 100)                     # cloth over the centre square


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


class SameColourObjects(unittest.TestCase):
    """The cloth is calibrated at the centre; other blue things must stay visible."""

    def setUp(self):
        self.small = (30, 30, 60, 60)
        self.large = (430, 20, 190, 190)          # larger than the cloth
        self.empty = put(put(room(), self.small), self.large)

    def start(self, background, first):
        tracker = app.new_tracker(first.shape)
        hue = app.sample_hue(first)
        app.cloak_alpha(first, hue, deque(maxlen=2), background, tracker)
        history = deque(maxlen=2)
        return lambda frame: app.cloak_alpha(frame, hue, history, background, tracker), tracker

    def test_stationary_and_larger_background_objects_stay_visible(self):
        frame = put(self.empty, CENTRE)
        step, _ = self.start(self.empty, frame)
        alpha = step(frame)
        self.assertGreater(covered(alpha, CENTRE), .99)
        self.assertEqual(covered(alpha, self.small), 0)
        self.assertEqual(covered(alpha, self.large), 0)

    def test_larger_new_distractor_does_not_take_over_a_moving_cloth(self):
        empty = room()
        step, _ = self.start(empty, put(empty, CENTRE))
        for x in range(270, 30, -20):             # cloth walks left, a larger blue object appears
            box = (x, 190, 100, 100)
            alpha = step(put(put(empty, self.large), box))
            self.assertGreater(covered(alpha, box), .99, x)
            self.assertEqual(covered(alpha, self.large), 0, x)

    def test_temporary_disappearance_and_reappearance(self):
        empty = room()
        step, tracker = self.start(empty, put(empty, CENTRE))
        step(put(empty, CENTRE))
        for i in range(40):                       # cloth gone; a much larger blue object stays
            alpha = step(put(empty, (400, 20, 230, 230)))
            self.assertEqual(float(alpha.max()), 0.0, i)      # no stale or wrong mask
        back = (60, 300, 100, 100)
        alpha = step(put(empty, back))
        self.assertGreater(covered(alpha, back), .99)
        self.assertEqual(tracker['lost'], 0)

    def test_ambiguous_reappearance_applies_no_effect(self):
        empty = room()
        step, tracker = self.start(empty, put(empty, CENTRE))
        app.forget_position(tracker)
        alpha = step(put(put(empty, (40, 40, 100, 100)), (450, 300, 100, 100)))
        self.assertEqual(float(alpha.max()), 0.0)

    def test_without_background_or_tracker_the_original_rule_applies(self):
        frame = put(self.empty, CENTRE)
        alpha = app.cloak_alpha(frame, app.sample_hue(frame), deque(maxlen=2))
        self.assertGreater(covered(alpha, self.large), .99)   # still the largest contour


class Lighting(unittest.TestCase):
    def changed(self, frame, background):
        none = np.zeros((H, W), np.float32)
        return app.lighting_changed(frame, background, none, none)

    def test_minor_change_is_compensated(self):
        background = room()
        frame = brighter(background, 12)
        none = np.zeros((H, W), np.float32)
        self.assertFalse(self.changed(frame, background))
        shift = float(np.median(app.brightness_shifts(frame, background, none, none)))
        self.assertAlmostEqual(shift, 12, delta=1)
        error = cv2.absdiff(app.adjust_brightness(background, shift), frame)
        self.assertLessEqual(int(error.max()), 1)

    def test_significant_change_is_detected(self):
        background = room()
        for amount in (40, -40):
            self.assertTrue(self.changed(brighter(background, amount), background), amount)


class CameraMovement(unittest.TestCase):
    def setUp(self):
        self.background = room()
        self.reference = app.find_features(self.background)
        self.none = np.zeros((H, W), np.float32)

    def test_still_camera(self):
        noise = np.random.default_rng(2).normal(0, 4, self.background.shape)
        frame = np.clip(self.background + noise, 0, 255).astype(np.uint8)
        self.assertFalse(app.camera_moved(self.reference, frame, self.none))

    def test_foreground_movement_is_not_camera_movement(self):
        person = room(seed=9)                     # a large textured object walking past
        for x in range(0, 401, 80):
            frame = self.background.copy()
            frame[60:460, x:x + 240] = person[60:460, x:x + 240]
            mask = self.none.copy()
            mask[60:460, x:x + 240] = 1
            self.assertFalse(app.camera_moved(self.reference, frame, self.none), x)   # not segmented
            self.assertFalse(app.camera_moved(self.reference, frame, mask), x)        # segmented

    def test_camera_translation_rotation_and_zoom(self):
        for dx, dy in ((12, 0), (0, -15), (40, 25)):
            self.assertTrue(app.camera_moved(self.reference, shifted(self.background, dx, dy), self.none), (dx, dy))
        for angle, scale in ((5, 1.0), (0, 1.08)):
            m = cv2.getRotationMatrix2D((W / 2, H / 2), angle, scale)
            frame = cv2.warpAffine(self.background, m, (W, H), borderMode=cv2.BORDER_REFLECT)
            self.assertTrue(app.camera_moved(self.reference, frame, self.none), (angle, scale))

    def test_completely_different_view(self):
        self.assertTrue(app.camera_moved(self.reference, room(seed=50), self.none))

    def test_plain_room_is_never_judged(self):
        plain = np.full((H, W, 3), 128, np.uint8)
        self.assertFalse(app.camera_moved(app.find_features(plain), room(), self.none))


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

    def test_cloak_camera_warning_suspend_and_recapture(self):
        empty = room()
        cloth = put(empty, CENTRE)
        moved = shifted(empty, 30, 18)
        scenes = {0: empty, 60: cloth, 100: put(moved, CENTRE), 140: moved, 200: put(moved, CENTRE)}
        keys = {1: 'b', 62: 't', 63: '2', 110: '1', 111: '2', 141: 'b', 202: 't', 215: 'q'}
        log = self.run_app(scenes, keys)
        inside = np.s_[200:280, 280:360]
        self.assertIn('Cloak | Hue', log[90][0])
        self.assertLess(np.abs(log[90][1][inside].astype(int) - empty[inside]).mean(), 3)   # cloth invisible
        self.assertIn('Camera moved', log[135][0])
        self.assertTrue(np.array_equal(self.body(log, 135), self.plain(put(moved, CENTRE))))   # effect suspended
        self.assertNotIn('Camera moved', log[198][0])                                        # B restored it
        self.assertIn('Cloak | Hue', log[212][0])
        self.assertLess(np.abs(log[212][1][inside].astype(int) - moved[inside]).mean(), 3)

    def test_lighting_minor_then_significant_then_recapture(self):
        empty = room()
        scenes = {0: empty, 60: put(empty, CENTRE), 80: put(brighter(empty, 12), CENTRE),
                  120: put(brighter(empty, 45), CENTRE), 170: brighter(empty, 45),
                  240: put(brighter(empty, 45), CENTRE)}
        keys = {1: 'b', 62: 't', 63: '2', 171: 'b', 242: 't', 255: 'q'}
        log = self.run_app(scenes, keys)
        inside = np.s_[200:280, 280:360]
        self.assertIn('Cloak | Hue', log[110][0])
        self.assertLess(np.abs(log[110][1][inside].astype(int) - brighter(empty, 12)[inside]).mean(), 3)
        self.assertIn('Lighting changed', log[160][0])
        self.assertTrue(np.array_equal(self.body(log, 160), self.plain(scenes[120])))
        self.assertIn('Leave view', log[200][0])                  # countdown after B
        self.assertTrue(np.array_equal(self.body(log, 200), self.plain(scenes[170])))
        self.assertIn('Cloak | Hue', log[252][0])

    def test_clones_are_dropped_when_the_camera_moves(self):
        empty = room()

        def box(i):
            return (60, 100, 120, 320) if i < 100 else (420, 100, 120, 320)

        def person(i):
            mask = np.zeros((H, W), np.float32)
            if 60 <= i < 150:
                x, y, w, h = box(i)
                mask[y:y + h, x:x + w] = 1
            return mask

        scenes = {0: empty, 60: put(empty, box(60), (40, 90, 150)), 100: put(empty, box(100), (40, 90, 150)),
                  150: shifted(empty, 35, 0)}
        keys = {1: 'b', 61: '3', 149: 'm', 190: 'q'}
        log = self.run_app(scenes, keys, person)
        self.assertIn('Clones: 2', log[145][0])
        self.assertIn('Camera moved', log[185][0])
        self.assertEqual(int(self.body(log, 185).max()), 0)       # mask view: nothing is applied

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
