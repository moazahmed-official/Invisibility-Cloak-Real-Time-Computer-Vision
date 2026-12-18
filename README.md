# Invisibility Cloak

Real-time colour-based invisibility and fading temporal clones, built with Python, OpenCV and NumPy.

**Minia National University**, Faculty of Computers and Artificial Intelligence  
**Course:** Computational Perception  
**Department:** Artificial Intelligence  
**Team:** 18  
**Course Instructor:** Dr. Mahmoud Dirar  
**Teaching Assistant:** Dr. Ahmed AbdAl-Montalib (author of the laboratory materials)  
**Course reference:** <https://ahmedabdalmontalib.github.io/computational-perception-labs/>

## Overview

A fixed webcam first captures the empty room. In cloak mode, pixels matching the colour of a chosen cloth are replaced with that stored background, so the cloth appears invisible. In clone mode, copies of a moving person are left behind and fade out over time.

## Deliverables

| Item | Editable | PDF |
|------|----------|-----|
| Project documentation | [DOCX](03_Documentation/Invisibility_Cloak_Project_Documentation.docx) | [PDF](03_Documentation/Invisibility_Cloak_Project_Documentation.pdf) |
| Presentation (30 slides) | [PPTX](04_Presentation/Invisibility_Cloak_Presentation.pptx) | [PDF](04_Presentation/Invisibility_Cloak_Presentation.pdf) |
| Arabic study guide | [DOCX](05_Study_Guide/Invisibility_Cloak_Arabic_Study_Guide.docx) | [PDF](05_Study_Guide/Invisibility_Cloak_Arabic_Study_Guide.pdf) |
| One-page project plan | [DOCX](06_Reports/One_Page_Plan.docx) | [PDF](06_Reports/One_Page_Plan.pdf) |
| Short report | [DOCX](06_Reports/Short_Report.docx) | [PDF](06_Reports/Short_Report.pdf) |

Team members are listed in [Team.txt](03_Documentation/Team.txt).

## Features

- Empty-background capture using a median of sampled frames
- Cloth colour sampling (circular HSV hue, including red)
- Mask cleaning with morphology and temporal smoothing
- Cloth tracking that ignores cloth-coloured objects already in the empty room
- Person segmentation with the PP-HumanSeg ONNX model, with background difference as a fallback
- Fading clones with the live person drawn in front (the buffer holds six; at most five are active at once)
- Compensation of small brightness changes; effects pause on a large lighting change
- Camera-movement detection that pauses the effects until the background is recaptured
- Mask view, snapshots, and effect or raw video recording with consent prompts

## Project structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── 01_Source_Code/      Application, segmentation helper and ONNX model
├── 02_Testing/          Functional test record, testing guide, regression tests and Testing_20/
├── 03_Documentation/    Project documentation and Team.txt
├── 04_Presentation/     Slides
├── 05_Study_Guide/      Arabic study guide
└── 06_Reports/          One-page plan and short report
```

## Installation

Requirements: Python 3, a webcam and a graphical desktop.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

On Windows, run `py -m venv .venv`, then `.venv\Scripts\activate`, and use `py` instead of `python3`. `labelme` is needed only for the testing workflow.

## Run

From the project root:

```bash
python3 01_Source_Code/Invisibility_Cloak.py
```

Answer `y` in the terminal only if everyone in front of the camera agrees. Recordings and snapshots are saved in the folder you run the command from.

Keep `segment_tools.py` and the `.onnx` file next to the application. Without them the program still runs, and clone mode uses background difference.

## Keyboard controls

Click the video window first.

| Key | Action |
|-----|--------|
| `1` | Normal view |
| `2` | Cloak mode |
| `3` | Fading clones mode |
| `B` | Capture the background (3 s to step out, then 2 s of sampling) |
| `T` | Sample the cloth colour from the centre square |
| `M` | Show or hide the mask |
| `C` | Clear clones |
| `R` | Start or stop recording the effect |
| `V` | Start or stop recording the raw camera |
| `S` | Save the current frame and mask |
| `Q` | Quit |

Typical use: press `B` and leave the view, hold the cloth in the centre square and press `T`, then press `2`. Press `3` and walk around to leave clones. Keep the camera fixed.

### Status messages

| Message | What to do |
|---------|------------|
| `Cloth not found: show it or press T` | Bring the cloth back into view, or hold it in the square and press `T` |
| `Lighting changed: step out and press B` | Restore the light or leave the view, then press `B` |
| `Camera moved: step out and press B` | Fix the camera, leave the view and press `B` |

The warnings stay until a new background has been captured.

## Evaluation results

These results were recorded by the team with the **original implementation**, before cloth tracking and the lighting and camera safeguards were added. The raw videos are not available, so the current version has not been re-evaluated on them.

| Measure | Result |
|---------|--------|
| Cloak Removal Rate (mean of 20 clips) | 89.71% |
| Wrong Replacement Rate (mean of 20 clips) | 9.04% |
| Functional tests (team-reported) | 19/19 PASS |

The test used five cloth colours under four lighting conditions, one frame per clip. The wrong replacement rate covers all non-cloth pixels, including visible people. Per-video results are in [test_results.csv](02_Testing/Testing_20/results/test_results.csv), functional checks in [functional_tests.csv](02_Testing/functional_tests.csv), and the method in [Testing_and_Demo.md](02_Testing/Testing_and_Demo.md).

## Regression checks

```bash
python3 -m unittest discover -s 02_Testing -p regression_tests.py -v
```

21 checks on synthetic frames, including the real main loop with a scripted camera and keyboard. They verify the implementation; they do not measure accuracy on real video.

## Testing materials

**Available:** test scripts, `settings.csv`, `frame_indices.json`, 20 ground-truth masks, 20 predicted masks, the results CSV and the functional test record.

**Not included:** the 20 raw videos, the extracted original frames and the LabelMe JSON annotations. Without them the batch pipeline (extraction, annotation, prediction) cannot be re-run from the original data.

## Limitations

- A cloth-coloured object that was not in the captured background can still be selected if it touches the cloth or has a similar size when the cloth is searched for again.
- Only a uniform brightness change is compensated; local shadows and colour shifts may not be detected.
- Camera movement pauses the effects and is not corrected. Shifts of a few pixels, or movement in a plain room, are not detected.
- A moving object may be mistaken for a person.
- Without the segmentation model, a sudden overall brightness change above about 25 grey levels makes the whole frame count as a person, so no lighting warning appears.
