# TESTING AND DEMO — INVISIBILITY CLOAK AUTO FADE

## 1. TEST VIDEO PREPARATION
Obtain consent from everyone before recording or saving evidence.
Keep the camera fixed. Record 20 original clips, around 5–10 seconds each.
Completed test design: five cloth colours (blue, yellow, red, orange and
purple) under four lighting conditions (medium, strong, low and normal). Keep the cloth visible at the beginning and midpoint.
Use a plain saturated cloth. Include both cloth and non-cloth pixels.
Use V in the webcam app to record raw footage, or use a normal camera.
Do not use the edited R output for testing. Keep original recordings.
If trimming is necessary, trim before extraction and do not change colours.

## 2. BATCH TESTING
Keep Testing_20 inside 02_Testing. Put the 20 clips in
02_Testing/Testing_20/videos and name them Video_01.mp4 through Video_20.mp4.
Open settings.csv and enter the actual colour and lighting for each video.
Leave hue blank unless the actual calibration value is already known.
Save and close Excel before running the scripts.

In the VS Code terminal, from the main project folder, run:

```bash
cd 02_Testing/Testing_20
py extract_frames.py
```

This saves one midpoint PNG per video in frames/ and records the zero-based
frame indices in frame_indices.json. Do not replace or edit the extracted images.

```bash
py get_hue.py
```

Select a small cloth-only region (at least 24 x 24 pixels) in the first frame
of each video and press Enter. Avoid hands, background and bright reflections.
The sampled hue is saved in settings.csv. Existing non-empty hues are skipped.
Use an initial calibration frame, not the annotated evaluation frame.

```bash
py -m labelme
```

Open the frames folder using Open Dir. For each PNG, draw polygons around all
visible cloth regions, label them cloth, and save the matching JSON in frames/.
Exclude hands and other non-cloth objects. Complete all annotations before
viewing predictions. Do not change annotations to improve scores.

```bash
py testing.py ground_truth
```

Creates 20 binary ground truth masks in ground_truth/.

```bash
py testing.py predict
```

Uses the actual project cloak_alpha function, saved hue and temporal history.
No background or tracker is passed, so this measures the colour pipeline only.
Output folders are created automatically.
Replays each video to the recorded evaluation frame and saves the binary
predicted mask in predicted/. The threshold is alpha >= 0.5.

```bash
py testing.py evaluate
```

Compares masks with matching video names and writes per-video results and
mean percentages to results/test_results.csv.

IMPORTANT: The current batch scripts expect all 20 named videos and matching
annotations. A single-video trial can stop at Video_02; frame_indices.json
may not be saved until extraction finishes. Do not duplicate clips to fill
missing slots. Before the final run, remove pilot-only outputs and reset pilot
hue entries for any replaced videos. Close Excel before writing CSV files.

## 3. EVALUATION METRICS
TP: correctly selected cloth pixels. FN: missed cloth pixels.  
FP: incorrectly selected non-cloth pixels. TN: correctly excluded non-cloth pixels.  
Cloak Removal Rate (%) = 100 * TP / (TP + FN).  
Wrong Replacement Rate (%) = 100 * FP / (FP + TN).  
The second metric includes all non-cloth pixels, including visible people,
not just the room. These are mask-based estimates, not direct measurements
of photorealistic invisibility or background reconstruction quality.
The completed test results (mean of 20 per-video percentages) are:
- Cloak Removal Rate:     89.71%
- Wrong Replacement Rate:  9.04%
See results/test_results.csv for individual video results. No pass threshold
was specified. The means are not the functional test pass rate.

## 4. FUNCTIONAL TESTING
The team reported that all 19 functional checks passed (19 PASS, 0 FAIL).
The separate record is functional_tests.csv. Checks cover background
capture, colour sampling, cloth movement, mask view, lighting warning, clone
creation, fading, clearing, Largest Contour Filtering, raw and edited recording,
snapshot, consent and normal view/exit. Repeat checks if the code is changed.
These 19 outcomes belong to the original implementation. Cloth tracking and the
lighting and camera safeguards were added later and have not been re-run
against this record.
Obtain consent before saving evidence.


## 4B. REGRESSION CHECKS OF THE SAFEGUARDS
From the project root:

```bash
python3 -m unittest discover -s 02_Testing -p regression_tests.py -v
```

21 synthetic checks: colour mask and red wrap-around, same-colour objects,
cloth movement and disappearance, lighting, camera movement, recapture, the
main loop, model loading and output folder creation.

Manual checks still to do with a real cloth and camera: same-colour object in
the room, cloth leaving and returning, dimming the light, nudging the camera,
and recovery with B.

## 5. LIVE DEMO PLAN (suggested order, not a fixed duration)
1. Introduce the project, obtain consent, fix the camera and show the cloth.
2. Press B and leave the view until the five-second background capture ends.
3. Return, hold the cloth in the centre square, press T, then press 2.
   Move the cloth to demonstrate the invisibility effect.
4. Press M to display the mask and M again to return to the effect.
5. Leave an object of the cloth colour in the room before pressing B, even a
   larger one. It should stay visible while the cloth disappears, provided the
   two do not touch.
6. Change the light enough to show the warning; the effect pauses. Empty the
   room and press B. Press T again if needed. Optionally nudge the camera to
   show the camera warning and repeat B.
7. Press 3, move between different positions and pause to leave clones.
   Observe a clone holding for 3 seconds and fading over the next 7 seconds.
   Walk in front of an old clone, then press C to clear the copies.
8. Press R, confirm consent with y in the terminal, focus the camera window,
   demonstrate the effect and press R again to stop. Play the saved MP4.
9. Show results/test_results.csv and the functional test record, stating the
   two measured averages and explaining one limitation.
Each of the ten students should demonstrate and explain their assigned part.
A short edited demo video can be recorded as supporting evidence; label it
as edited and share it only with the consent of everyone shown. R records
the effect without the HUD. V is for raw test clips, not the edited demo.

## 6. KEYBOARD CONTROLS
1 Normal | 2 Cloak | 3 Fading clones | B Capture background | T Sample colour  
M Toggle mask | C Clear clones | R Edited recording | V Raw recording  
S Save current raw frame and mask (obtain consent first) | Q Quit

## 7. FINAL SUBMISSION
Include the project code, required model/helper files, test videos, annotated
frames and masks, results, functional test record, one-page plan and short
report. The report has been updated with the two overall measured averages
and the team-reported functional outcomes. Keep only consented evidence.
Do not crop, blur or otherwise edit the evaluated originals after testing;
use separate anonymised copies for public demonstration. If submitted test
inputs are changed, regenerate matching evidence and rerun evaluation.
