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

A fixed webcam first captures the empty room. In cloak mode, pixels matching the colour of a red, blue or yellow cloth are replaced with that stored background, so the cloth appears invisible. In clone mode, copies of a moving person are left behind and fade out over time.

## Deliverables

| Item | Editable | PDF |
|------|----------|-----|
| Project documentation | [DOCX](03_Documentation/Invisibility_Cloak_Project_Documentation.docx) | [PDF](03_Documentation/Invisibility_Cloak_Project_Documentation.pdf) |
| Presentation (27 slides) | [PPTX](04_Presentation/Invisibility_Cloak_Presentation.pptx) | [PDF](04_Presentation/Invisibility_Cloak_Presentation.pdf) |
| Arabic study guide | [DOCX](05_Study_Guide/Invisibility_Cloak_Arabic_Study_Guide.docx) | [PDF](05_Study_Guide/Invisibility_Cloak_Arabic_Study_Guide.pdf) |
| One-page project plan | [DOCX](06_Reports/One_Page_Plan.docx) | [PDF](06_Reports/One_Page_Plan.pdf) |
| Short report | [DOCX](06_Reports/Short_Report.docx) | [PDF](06_Reports/Short_Report.pdf) |

Team members are listed in [Team.txt](03_Documentation/Team.txt).

## Features

- Empty-background capture using a median of sampled frames
- Red, blue and yellow cloth calibration (circular HSV hue, so red works)
- Same-colour background suppression: cloth-coloured scenery in the empty room stays visible
- Mask cleaning with morphology, largest-contour selection and temporal smoothing
- Person segmentation with the PP-HumanSeg ONNX model, with background difference as a fallback
- Fading clones with the live person drawn in front (the buffer holds six; at most five are active at once)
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
| `T` | Calibrate the cloth colour from the centre square |
| `M` | Show or hide the mask |
| `C` | Clear clones |
| `R` | Start or stop recording the effect |
| `V` | Start or stop recording the raw camera |
| `S` | Save the current frame and mask |
| `Q` | Quit |

Typical use: press `B` and leave the view, hold the cloth in the centre square and press `T`, then press `2`. Press `3` and walk around to leave clones.

Keep the camera fixed and the light steady. The program does not detect changes of lighting or camera position: press `B` again after one.

### Supported colours

| Colour | OpenCV hue accepted by `T` |
|--------|----------------------------|
| Red | 165–179 and 0–5 |
| Yellow | 18–35 |
| Blue | 95–130 |

### Status messages

| Message | What to do |
|---------|------------|
| `No clear colour: fill the centre square` | Fill the square with the cloth and press `T` again |
| `Unsupported (hue N): use red, blue or yellow` | Use a supported cloth; the previous colour is kept |
| `Press B and leave camera view first` | Clone mode needs a background |

## Evaluation and verification

Four kinds of evidence, kept separate:

| Evidence | Applies to | Result |
|----------|------------|--------|
| Original five-colour evaluation, mean of 20 clips | Original implementation | Cloak Removal Rate 89.71%, Wrong Replacement Rate 9.04% |
| Historical red, blue and yellow subset, mean of 12 of those clips | Original implementation | 99.94% and 1.21% |
| Automated regression tests (synthetic frames) | Final version | 15 of 15 pass |
| Manual functional verification with a camera, confirmed by the team | Final version | Approved, 19 December 2026 |

The subset is recalculated from the same results file; it is not a new evaluation. The raw videos are not available, so the final version has not been re-measured on them. The wrong replacement rate covers all non-cloth pixels, including visible people. The team also reported 19/19 functional checks for the original implementation; two of them (F05, F14) tested a lighting warning that has since been removed.

Per-video results are in [test_results.csv](02_Testing/Testing_20/results/test_results.csv), the functional record in [functional_tests.csv](02_Testing/functional_tests.csv), and the method in [Testing_and_Demo.md](02_Testing/Testing_and_Demo.md).

## Regression checks

```bash
python3 -m unittest discover -s 02_Testing -p regression_tests.py -v
```

15 checks on synthetic frames, including the real main loop with a scripted camera and keyboard. They verify behaviour; they do not measure accuracy on real video.

## Testing materials

**Available:** test scripts, `settings.csv`, `frame_indices.json`, 20 ground-truth masks, 20 predicted masks, the results CSV and the functional test record.

**Not included:** the 20 raw videos, the extracted original frames and the LabelMe JSON annotations. Without them the batch pipeline (extraction, annotation, prediction) cannot be re-run from the original data.

## Limitations

- Only red, blue and yellow cloths are accepted. An orange cloth with a hue of 5 or lower is accepted as red.
- A cloth-coloured object that appeared after the background capture can still be selected if it is larger than the cloth or touches it.
- Changes of lighting or camera position are not detected; they can leave the background wrong and stop the same-colour suppression from working.
- A moving object may be mistaken for a person, and segmentation errors give imperfect clones.
