# Adaptive Camera-Agnostic Monocular Depth Estimation

This project estimates the depth (distance) of vehicles from a single camera using bounding box sequences. The main idea is to use angular measurements instead of pixel measurements, which makes the model work across different cameras without retraining.

<p align="center">
  <img src="assets/demo_dashcam_bilkent.png" alt="Demo on dashcam footage" width="100%">
</p>

The image above shows the model running on dashcam footage recorded near Bilkent University in Ankara. This camera and location were never seen during training - the model just works out of the box.

## What this project does

The model takes 2D bounding boxes (from any object detector like YOLO) and predicts how far away each vehicle is. It uses a sequence of frames to track objects over time, which helps smooth out the predictions.

The key contribution is making the depth estimation work across different cameras. Most depth models are trained on one dataset and fail when you use a different camera. This model uses angular features (how big an object appears in degrees, not pixels) which are the same regardless of camera resolution or focal length.

### Results

| Dataset | Pinhole Baseline | Our Model | 
|---------|------------------|-----------|
| KITTI (test set) | 3.05m MAE | 2.41m MAE |
| nuScenes (never trained on this) | 6.32m MAE | 4.84m MAE |

The nuScenes result is the interesting one - the model was only trained on KITTI (recorded in Germany with one camera) but works on nuScenes (recorded in Singapore with a completely different camera).

<p align="center">
  <img src="assets/results_error_distribution.jpg" alt="Error distribution comparison" width="100%">
</p>

The histogram shows our model (blue/red) has more predictions with low error compared to the baseline (gray).

### More detailed results

KITTI test set (same camera as training):

<p align="center">
  <img src="assets/results_kitti_scatter.png" alt="KITTI scatter plot" width="70%">
</p>

nuScenes (different camera, different country, no fine-tuning):

<p align="center">
  <img src="assets/results_nuscenes_scatter.png" alt="nuScenes scatter plot" width="70%">
</p>

## How it works

The architecture follows a simple idea from Kalman filtering: use physics to make a prediction, then use a neural network to correct it.

1. Convert bounding box to angular features (camera-independent)
2. Feed sequence through temporal convolutions
3. Compute physics-based depth estimate: Z = focal_length * real_height / pixel_height
4. Neural network predicts a bounded correction: Z_final = Z_physics + tanh(correction) * 20m

The correction is bounded by tanh so the network cant predict something completely wrong - it can only adjust the physics estimate by at most 20 meters.

### Why angular features matter

Same car at 30 meters looks different on different cameras:
- KITTI camera (f=721px): bounding box is 37 pixels tall
- nuScenes camera (f=1266px): bounding box is 64 pixels tall

But the angular size is the same on both: about 2.9 degrees. By converting to angles, the model doesnt need to know anything about the specific camera.

## Project structure
```
adaptive-depth-estimation/
├── train_adaptive_tbd.py    # Main script - model definition, training, evaluation
├── main.py                  # Full pipeline with YOLOv8 detection
├── cross_dataset_eval.py    # Evaluation on nuScenes (cross-camera test)
├── track_dashcam.py         # Run on your own dashcam videos
├── plot_project_results.py  # Generate the result plots
├── create_plots.py          # Additional plotting utilities
├── kitti_loader.py          # KITTI dataset loader
├── kalman_tracker.py        # Kalman filter for tracking
├── assets/                  # Images for this readme
└── docs/                    # Project report
```

## Installation
```bash
pip install torch numpy matplotlib opencv-python scipy filterpy tqdm
```

For the full pipeline with object detection:
```bash
pip install ultralytics
```

For nuScenes evaluation:
```bash
pip install nuscenes-devkit
```

## Usage

### Training
```bash
python train_adaptive_tbd.py --data_path ~/Desktop/KITTI --epochs 150
```

Training takes about 30-60 minutes on a GPU. The model is pretty small (~500K parameters) so it is fast.

### Running on your own videos

Use main.py to run the full pipeline on any video. It uses YOLOv8 for detection and our model for depth estimation.

## Datasets

### KITTI

<p align="center">
  <img src="assets/kitti_example.png" alt="KITTI example frame" width="100%">
</p>

The KITTI tracking benchmark has 21 sequences with ground truth 3D positions for all vehicles. We use sequences 0-14 for training, 15-17 for validation, and 18-20 for testing.

Download: https://www.cvlibs.net/datasets/kitti/eval_tracking.php

### nuScenes

<p align="center">
  <img src="assets/nuscenes_map.png" alt="nuScenes recording area" width="60%">
</p>

nuScenes was recorded in Boston and Singapore with different cameras than KITTI. We only use it for evaluation to test cross-camera generalization.

Download: https://www.nuscenes.org/

## Technical details

### Input features (12 dimensions per timestep)

- Vertical angular size (radians)
- Horizontal angular size (radians)  
- Normalized x position
- Normalized y position
- Aspect ratio
- Normalized area
- Plus temporal derivatives of all the above

### Loss function

The loss combines several terms:
- Scale-invariant depth loss (errors at far distances shouldnt dominate)
- Temporal smoothness (depth shouldnt jump around)
- Ordinal ranking (if A is closer than B in frame 1, it should stay that way)

### Vehicle heights

The physics model needs to know how tall vehicles actually are. We use:
- Car: 1.52m
- Van: 2.00m
- Truck: 2.50m
- Pedestrian: 1.70m

These are approximate averages. The neural network learns to correct for variations.

## References

- KITTI: Geiger et al., "Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite", CVPR 2012
- nuScenes: Caesar et al., "nuScenes: A multimodal dataset for autonomous driving", CVPR 2020  
- FiLM conditioning: Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer", AAAI 2018

## Author

Huseyin Tunc  
Bilkent University, Mechanical Engineering  
ME-471 Control Systems - Final Project
