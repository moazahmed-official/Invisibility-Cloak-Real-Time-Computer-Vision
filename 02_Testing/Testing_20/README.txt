Keep Testing_20 inside 02_Testing; the scripts load Invisibility_Cloak.py from ../../01_Source_Code.
Put Video_01.mp4 through Video_20.mp4 in videos. Fill color and lighting in settings.csv; leave hue blank unless measured during recording. Close Excel.
From the project root terminal:
cd 02_Testing/Testing_20
py extract_frames.py
py get_hue.py
py -m labelme
Open frames in LabelMe, annotate each PNG with polygon label cloth, save JSON beside PNG.
py testing.py ground_truth
py testing.py predict
py testing.py evaluate
The scripts create frames, ground_truth, predicted and results when missing; you supply videos.
Results: results/test_results.csv.
Use a cloth-only region at least 24x24 pixels in the first frame for hue calibration. Do not change extracted PNGs or videos after annotation. The extractor saves frame_indices.json; prediction checks exact frame equality. If rerunning with new videos, start with a fresh Testing_20 folder.
Metrics use alpha >= 0.5; they measure mask coverage, not full visual quality.
