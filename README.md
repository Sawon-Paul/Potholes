# Pothole Detector

Finds potholes in photos, road videos and live webcam footage with a YOLO model trained on one class: pothole.

## Files

| File | What it does |
|---|---|
| `python train.py` | Trains the model for 80 epochs at 640 px, on the GPU if there is one |
| `predict.py` | Checks one photo and prints a confidence score for each pothole |
| `predict_advanced.py` | Runs on a webcam or video, shows the FPS and saves the marked-up video |
| `data.yaml` | Dataset settings |
| `train`, `valid` | Dataset: 2,067 training and 16 validation images |

## Run it

```
pip install ultralytics opencv-python
python "python train.py"
```

The trained model is not in this repo, so train it first. The script prints where it saved `best.pt`.

- `predict.py` reads it from `runs/detect/Pothole_Model/run_1/weights/best.pt`. Set `test_image` in the script to the photo you want to check.
- `predict_advanced.py` expects a copy next to the scripts, named `pothole_best_model.pt`.

```
python predict_advanced.py
```

Choose the webcam or a video file. Press `q` to stop.

With only 16 validation images, treat the accuracy scores from training as a rough guide.

## Dataset

[Pothole detection, version 2](https://app.roboflow.com/raj-dalsaniya/pothole-detection-isju5/2) from Roboflow, by raj-dalsaniya. `data.yaml` lists its licence as Private, so check with its owner before reusing the images.

## Built with

Python, Ultralytics YOLO, OpenCV, PyTorch
