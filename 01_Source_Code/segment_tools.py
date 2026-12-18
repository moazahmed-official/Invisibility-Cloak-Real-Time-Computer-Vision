"""segment_tools.py: where the people are in an image (Lab 8).
Keep this file and its ONNX model in the project folder."""
import os
import cv2

# Load the Lab 8 model from this file's folder, not the terminal's current folder.
model_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "human_segmentation_pphumanseg_2023mar.onnx"
)
people = cv2.dnn.readNet(model_path)


def person_prob(img):
    """The probability of "person" at every pixel, from 0 to 1."""
    people.setInput(cv2.dnn.blobFromImage(
        img, 1 / 127.5, (192, 192), (127.5,) * 3, swapRB=True
    ))
    p = people.forward()[0][1]
    return cv2.resize(p, (img.shape[1], img.shape[0]))
