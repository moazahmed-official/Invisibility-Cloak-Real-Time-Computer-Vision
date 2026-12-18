# Invisibility Cloak

Real-time colour-based invisibility and fading temporal clones, built with Python, OpenCV and NumPy.

**Minia National University**, Faculty of Computers and Artificial Intelligence  
**Course:** Computational Perception  
**Course Instructor:** Dr. Mahmoud Dirar  
**Teaching Assistant:** Dr. Ahmed AbdAl-Montalib (author of the laboratory materials)  
**Course reference:** <https://ahmedabdalmontalib.github.io/computational-perception-labs/>

## Overview

A fixed webcam first captures the empty room. In cloak mode, pixels matching the colour of a chosen cloth are replaced with that stored background, so the cloth appears invisible. In clone mode, copies of a moving person are left behind and fade out over time.

## Features

- Empty-background capture using a median of sampled frames
- Cloth colour sampling (circular HSV hue, including red)
- Mask cleaning with morphology, largest-contour filtering and temporal smoothing
- Person segmentation with the PP-HumanSeg ONNX model, with background difference as a fallback
- Up to six fading clones, with the live person drawn in front
- Lighting-change warning
- Mask view, snapshots, and effect or raw video recording with consent prompts

## Project structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── 01_Source_Code/      Application, segmentation helper and ONNX model
├── 02_Testing/          Functional test record, testing guide and Testing_20/
├── 03_Documentation/    Team.txt (currently empty)
├── 04_Presentation/     Reserved
├── 05_Study_Guide/      Reserved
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

## Evaluation results

These are the existing results recorded by the team. They were not re-measured while organizing the project.

| Measure | Result |
|---------|--------|
| Cloak Removal Rate (mean of 20 clips) | 89.71% |
| Wrong Replacement Rate (mean of 20 clips) | 9.04% |
| Functional tests (team-reported) | 19/19 PASS |

The test used five cloth colours under four lighting conditions, one frame per clip. The wrong replacement rate covers all non-cloth pixels, including visible people. Per-video results are in [test_results.csv](02_Testing/Testing_20/results/test_results.csv), functional checks in [functional_tests.csv](02_Testing/functional_tests.csv), and the method in [Testing_and_Demo.md](02_Testing/Testing_and_Demo.md).

## Testing materials

**Available:** test scripts, `settings.csv`, `frame_indices.json`, 20 ground-truth masks, 20 predicted masks, the results CSV and the functional test record.

**Not included:** the 20 raw videos, the extracted original frames and the LabelMe JSON annotations. Without them the batch pipeline (extraction, annotation, prediction) cannot be re-run from the original data.

## Limitations

Similar colours in the room can also disappear, and a larger object of the same colour may be selected instead of the cloth. A moving object may be mistaken for a person, local lighting changes may not trigger the warning, and the camera must stay fixed.
