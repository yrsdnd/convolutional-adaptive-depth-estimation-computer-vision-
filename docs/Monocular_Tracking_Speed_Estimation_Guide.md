# Hybrid Mono-Camera Tracking & Speed Estimation System
## Comprehensive Implementation Guide for Control Systems Course

**Project Duration:** 10 Hours  
**Core Innovation:** Temporal Geometric State Estimator using Kalman Filter with Pinhole Measurement Model

---

## Part 1: Technical Review of Your Proposal

### 1.1 Geometric Model Assessment

Your pinhole measurement model is fundamentally sound but requires modifications:

**The Core Equation:**
$$Z = \frac{f \cdot H_{real}}{h_{pixel}}$$

**Critical Issues:**

1. **Non-linearity:** The relationship $Z \propto 1/h$ is hyperbolic, NOT linear
2. **Heteroscedastic Noise:** Pixel quantization error $\Delta h = \pm 1$ causes depth error:
   $$\Delta Z \approx Z^2 \cdot \frac{\Delta h}{f \cdot H_{real}}$$
3. **Noise variance grows QUADRATICALLY with distance**

**Recommendation:** Implement one of these approaches:

| Approach | Complexity | Accuracy | Recommended For |
|----------|------------|----------|-----------------|
| Linear KF + Adaptive R | Low | Moderate | 10-hour deadline ✓ |
| Extended Kalman Filter (EKF) | Medium | High | If time permits |
| Unscented Kalman Filter (UKF) | High | Highest | Research extension |

**For your deadline, use Linear KF with Adaptive Measurement Covariance:**
```python
R(t) = R_base * (Z_predicted / Z_reference)**2
```
where `Z_reference` is typically 20-30 meters (mid-range)

### 1.2 Repository Compatibility Assessment

**The `luk-st/vehicle-distance-estimation` repo:**
- ✅ Uses KITTI Object Detection dataset
- ✅ YOLOv8 pre-trained on KITTI classes
- ✅ Outputs bounding boxes with height information
- ⚠️ Designed for static images, NOT tracking sequences
- ⚠️ Requires directory restructuring for tracking

**Better Alternative Found:** `sam-kinstlinger/Object_Tracking_KITTI`
- ✅ YOLOv8 + DeepSORT on KITTI Tracking
- ✅ Already outputs velocity information
- ✅ Native tracking sequence support
- ✅ Kalman Filter already integrated in DeepSORT (you can modify/replace it)

### 1.3 Feasibility Assessment

**10-Hour Timeline:** FEASIBLE with the right approach

| Phase | Time | Task |
|-------|------|------|
| Setup | 1.5h | Download dataset, repos, dependencies |
| Integration | 2h | Merge perception with your Kalman module |
| Implementation | 3h | Custom Kalman Filter with pinhole model |
| Testing | 2h | Run on KITTI sequences, collect metrics |
| Documentation | 1.5h | Results, plots, report |

---

## Part 2: Recommended Architecture

### 2.1 System Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                    PERCEPTION MODULE (Pre-trained)                   │
│  ┌───────────────┐    ┌─────────────────┐    ┌─────────────────┐   │
│  │ KITTI Image   │───▶│ YOLOv8 Detector │───▶│ 2D BBox Output  │   │
│  │ Sequence      │    │ (Pre-trained)   │    │ (u,v,w,h,class) │   │
│  └───────────────┘    └─────────────────┘    └────────┬────────┘   │
└───────────────────────────────────────────────────────│────────────┘
                                                        │
                                                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│               YOUR UNIQUE CONTRIBUTION: STATE ESTIMATOR              │
│  ┌──────────────────┐    ┌────────────────────────┐                 │
│  │ Pinhole Model    │    │ Temporal Kalman Filter │                 │
│  │ Z = f*H/h_pixel  │───▶│ x = [Z, Vz, Vy, Vx]    │                 │
│  │ (Observation H)  │    │ Constant Velocity      │                 │
│  └──────────────────┘    └───────────┬────────────┘                 │
│                                      │                               │
│  ┌──────────────────┐                │                               │
│  │ Adaptive R(t)    │────────────────┤                               │
│  │ R = R0*(Z/Zref)² │                │                               │
│  └──────────────────┘                ▼                               │
│                          ┌──────────────────────┐                    │
│                          │ Smoothed State Est.  │                    │
│                          │ [Z, Vz, Vy, Vx]_est  │                    │
│                          └──────────┬───────────┘                    │
└─────────────────────────────────────│───────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     VALIDATION MODULE                                │
│  ┌──────────────────┐    ┌───────────────────────┐                  │
│  │ KITTI Labels     │───▶│ Error Metrics         │                  │
│  │ Ground Truth 3D  │    │ - Depth RMSE          │                  │
│  │ + OXTS Ego-motion│    │ - Velocity MAE        │                  │
│  └──────────────────┘    │ - Temporal Consistency│                  │
│                          └───────────────────────┘                  │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 State Space Formulation

**State Vector:**
$$\mathbf{x} = [Z, V_Z, y, V_y, x, V_x]^T$$

where:
- $Z$ = depth (distance from camera)
- $V_Z$ = radial velocity (approaching/receding)
- $y, x$ = lateral position in image plane (mapped to world)
- $V_y, V_x$ = lateral velocities

**Process Model (Constant Velocity):**
$$\mathbf{x}_{k+1} = \mathbf{F} \cdot \mathbf{x}_k + \mathbf{w}_k$$

$$\mathbf{F} = \begin{bmatrix} 
1 & \Delta t & 0 & 0 & 0 & 0 \\
0 & 1 & 0 & 0 & 0 & 0 \\
0 & 0 & 1 & \Delta t & 0 & 0 \\
0 & 0 & 0 & 1 & 0 & 0 \\
0 & 0 & 0 & 0 & 1 & \Delta t \\
0 & 0 & 0 & 0 & 0 & 1
\end{bmatrix}$$

**Measurement Model (Pinhole Geometry):**
$$z_k = h(\mathbf{x}_k) = \frac{f \cdot H_{real}}{Z}$$

For Linear KF approximation:
$$\mathbf{H} = \begin{bmatrix} 1 & 0 & 0 & 0 & 0 & 0 \end{bmatrix}$$

(Direct observation of Z from pinhole equation)

**Adaptive Measurement Covariance:**
$$R_k = R_0 \cdot \left(\frac{\hat{Z}_{k|k-1}}{Z_{ref}}\right)^2$$

---

## Part 3: What to Download

### 3.1 Dataset: KITTI Tracking Benchmark

**Download from:** https://www.cvlibs.net/datasets/kitti/eval_tracking.php

**Required Files:**
```
data_tracking_image_2.zip     # Left color camera images (11 GB)
data_tracking_calib.zip       # Camera calibration matrices
data_tracking_label_2.zip     # Ground truth labels (training only)
data_tracking_oxts.zip        # GPS/IMU ego-motion data
```

**Direct Download Commands:**
```bash
# Create project directory
mkdir -p ~/tracking_project/data/KITTI/tracking
cd ~/tracking_project/data/KITTI/tracking

# Download (you need to register on KITTI website first)
wget https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_image_2.zip
wget https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_calib.zip
wget https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_label_2.zip
wget https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_oxts.zip

# Extract
unzip data_tracking_image_2.zip
unzip data_tracking_calib.zip
unzip data_tracking_label_2.zip
unzip data_tracking_oxts.zip
```

**Expected Directory Structure:**
```
tracking/
├── training/
│   ├── image_02/          # RGB images by sequence
│   │   ├── 0000/          # Sequence 0000
│   │   │   ├── 000000.png
│   │   │   ├── 000001.png
│   │   │   └── ...
│   │   ├── 0001/
│   │   └── ...
│   ├── label_02/          # Ground truth labels
│   │   ├── 0000.txt
│   │   ├── 0001.txt
│   │   └── ...
│   ├── calib/             # Calibration files
│   │   ├── 0000.txt
│   │   └── ...
│   └── oxts/              # GPS/IMU data
│       ├── 0000/
│       │   ├── 0000.txt
│       │   └── ...
│       └── ...
└── testing/
    └── ...
```

### 3.2 Pre-trained Models & Repositories

**Option A: Recommended (Quickest Path)**
```bash
# Clone the KITTI tracking repo with YOLOv8 + DeepSORT
git clone https://github.com/sam-kinstlinger/Object_Tracking_KITTI.git
cd Object_Tracking_KITTI

# Install requirements
pip install -r requirements.txt
pip install ultralytics  # YOLOv8
pip install filterpy     # Kalman Filter library
```

**Option B: More Control (Build from Components)**
```bash
# YOLO detector
pip install ultralytics

# Download KITTI-trained YOLOv8 weights
wget https://huggingface.co/lukasz-staniszewski/depth-anything-metric-kitti-small/resolve/main/yolo_best.pt

# DeepSORT for reference
git clone https://github.com/nwojke/deep_sort.git

# Kalman Filter library
pip install filterpy
```

### 3.3 Required Python Packages

```bash
pip install numpy opencv-python matplotlib scipy filterpy
pip install ultralytics  # YOLOv8
pip install torch torchvision  # PyTorch backend
pip install pandas  # Data handling
pip install tqdm  # Progress bars
```

---

## Part 4: Implementation Guide

### 4.1 Project Structure

```
tracking_project/
├── data/
│   └── KITTI/
│       └── tracking/
│           ├── training/
│           └── testing/
├── models/
│   └── yolo_kitti.pt          # Pre-trained weights
├── src/
│   ├── detector.py            # YOLO wrapper
│   ├── kalman_tracker.py      # YOUR CONTRIBUTION
│   ├── kitti_loader.py        # Dataset loader
│   ├── evaluator.py           # Metrics computation
│   └── visualizer.py          # Plotting
├── outputs/
│   ├── results/
│   └── videos/
├── main.py
└── requirements.txt
```

### 4.2 Core Implementation: Your Kalman Filter

```python
# src/kalman_tracker.py
"""
Temporal Geometric State Estimator using Pinhole Measurement Model
Your unique contribution for the Control Systems course
"""

import numpy as np
from filterpy.kalman import KalmanFilter

class PinholeKalmanTracker:
    """
    Kalman Filter for monocular depth and velocity estimation.
    
    State vector: [Z, Vz, y, Vy, x, Vx]
    - Z: depth (distance from camera)
    - Vz: radial velocity
    - y, x: image-plane position (world coords)
    - Vy, Vx: lateral velocities
    """
    
    def __init__(self, focal_length, real_height=1.5, dt=0.1):
        """
        Initialize the Kalman Filter.
        
        Args:
            focal_length: Camera focal length in pixels (from KITTI calib)
            real_height: Assumed real-world object height (1.5m for cars)
            dt: Time step between frames (0.1s for 10Hz KITTI)
        """
        self.f = focal_length
        self.H_real = real_height
        self.dt = dt
        
        # 6-state Kalman Filter
        self.kf = KalmanFilter(dim_x=6, dim_z=3)
        
        # State transition matrix (Constant Velocity Model)
        self.kf.F = np.array([
            [1, dt, 0, 0, 0, 0],   # Z = Z + Vz*dt
            [0, 1, 0, 0, 0, 0],    # Vz = Vz
            [0, 0, 1, dt, 0, 0],   # y = y + Vy*dt
            [0, 0, 0, 1, 0, 0],    # Vy = Vy
            [0, 0, 0, 0, 1, dt],   # x = x + Vx*dt
            [0, 0, 0, 0, 0, 1]     # Vx = Vx
        ])
        
        # Measurement matrix (observe Z, y, x)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0],  # Observe Z
            [0, 0, 1, 0, 0, 0],  # Observe y
            [0, 0, 0, 0, 1, 0]   # Observe x
        ])
        
        # Process noise covariance (tunable)
        q = 0.1  # Process noise scale
        self.kf.Q = np.eye(6) * q
        self.kf.Q[1, 1] = 0.5  # Higher uncertainty in velocity
        self.kf.Q[3, 3] = 0.5
        self.kf.Q[5, 5] = 0.5
        
        # Base measurement noise covariance
        self.R_base = np.diag([2.0, 5.0, 5.0])  # Z, y, x uncertainties
        
        # Initial covariance
        self.kf.P = np.eye(6) * 100
        
        # Reference depth for adaptive R
        self.Z_ref = 25.0  # meters
        
        self.initialized = False
        self.track_id = None
        self.age = 0
        self.hits = 0
        self.time_since_update = 0
        
    def pinhole_depth(self, bbox_height):
        """
        Compute depth from bounding box height using pinhole model.
        
        Z = f * H_real / h_pixel
        """
        if bbox_height <= 0:
            return None
        return (self.f * self.H_real) / bbox_height
    
    def adaptive_R(self, predicted_Z):
        """
        Adaptive measurement covariance - increases with distance.
        
        R(Z) = R_base * (Z / Z_ref)^2
        """
        scale = (predicted_Z / self.Z_ref) ** 2
        return self.R_base * scale
    
    def initialize(self, bbox, track_id):
        """
        Initialize tracker with first detection.
        
        Args:
            bbox: [x1, y1, x2, y2] bounding box
            track_id: Unique identifier for this track
        """
        x1, y1, x2, y2 = bbox
        h = y2 - y1
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        
        # Compute initial depth
        Z = self.pinhole_depth(h)
        if Z is None or Z <= 0 or Z > 100:
            Z = 30.0  # Default fallback
        
        # Initialize state
        self.kf.x = np.array([
            Z,    # Initial depth
            0,    # Initial radial velocity (unknown)
            cy,   # y position
            0,    # y velocity
            cx,   # x position
            0     # x velocity
        ]).reshape(-1, 1)
        
        self.track_id = track_id
        self.initialized = True
        self.hits = 1
        self.age = 1
        
    def predict(self):
        """
        Predict next state using constant velocity model.
        """
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return self.kf.x.flatten()
    
    def update(self, bbox):
        """
        Update state with new measurement.
        
        Args:
            bbox: [x1, y1, x2, y2] detected bounding box
        """
        x1, y1, x2, y2 = bbox
        h = y2 - y1
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        
        # Compute depth measurement from pinhole model
        Z_measured = self.pinhole_depth(h)
        if Z_measured is None or Z_measured <= 0 or Z_measured > 100:
            return  # Skip invalid measurements
        
        # Adaptive measurement covariance
        predicted_Z = max(self.kf.x[0, 0], 5.0)  # Avoid division issues
        self.kf.R = self.adaptive_R(predicted_Z)
        
        # Measurement vector
        z = np.array([Z_measured, cy, cx]).reshape(-1, 1)
        
        # Kalman update
        self.kf.update(z)
        
        self.hits += 1
        self.time_since_update = 0
        
    def get_state(self):
        """
        Get current state estimate.
        
        Returns:
            dict with Z, Vz, y, Vy, x, Vx, speed_mps
        """
        x = self.kf.x.flatten()
        
        # Compute total speed magnitude
        speed = np.sqrt(x[1]**2 + x[3]**2 + x[5]**2)
        
        return {
            'Z': x[0],       # Depth (meters)
            'Vz': x[1],      # Radial velocity (m/s)
            'y': x[2],       # Vertical position
            'Vy': x[3],      # Vertical velocity
            'x': x[4],       # Horizontal position
            'Vx': x[5],      # Horizontal velocity
            'speed_mps': speed,
            'speed_kmph': speed * 3.6,
            'track_id': self.track_id,
            'age': self.age,
            'hits': self.hits
        }


class MultiObjectKalmanTracker:
    """
    Manages multiple PinholeKalmanTracker instances for multi-object tracking.
    """
    
    def __init__(self, focal_length, real_height=1.5, dt=0.1,
                 max_age=30, min_hits=3, iou_threshold=0.3):
        """
        Args:
            focal_length: Camera focal length in pixels
            real_height: Assumed object height
            dt: Frame time interval
            max_age: Max frames to keep tracker without updates
            min_hits: Min hits before tracker is confirmed
            iou_threshold: IoU threshold for association
        """
        self.focal_length = focal_length
        self.real_height = real_height
        self.dt = dt
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        
        self.trackers = []
        self.next_id = 1
        
    def iou(self, bbox1, bbox2):
        """Compute Intersection over Union."""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        
        return inter / (area1 + area2 - inter + 1e-6)
    
    def state_to_bbox(self, tracker):
        """Convert tracker state to approximate bbox for association."""
        state = tracker.get_state()
        Z = state['Z']
        cx, cy = state['x'], state['y']
        
        # Approximate bbox from depth
        h_approx = (tracker.f * tracker.H_real) / Z
        w_approx = h_approx * 1.5  # Approximate aspect ratio
        
        return [cx - w_approx/2, cy - h_approx/2, 
                cx + w_approx/2, cy + h_approx/2]
    
    def update(self, detections):
        """
        Update trackers with new detections.
        
        Args:
            detections: List of [x1, y1, x2, y2, confidence, class_id]
            
        Returns:
            List of active track states
        """
        # Predict all trackers
        for tracker in self.trackers:
            tracker.predict()
        
        if len(detections) == 0:
            # Remove dead trackers
            self.trackers = [t for t in self.trackers 
                           if t.time_since_update < self.max_age]
            return [t.get_state() for t in self.trackers 
                   if t.hits >= self.min_hits]
        
        # Associate detections with trackers using Hungarian algorithm
        from scipy.optimize import linear_sum_assignment
        
        det_bboxes = [d[:4] for d in detections]
        
        if len(self.trackers) > 0:
            # Build cost matrix (negative IoU)
            cost_matrix = np.zeros((len(self.trackers), len(det_bboxes)))
            for t_idx, tracker in enumerate(self.trackers):
                pred_bbox = self.state_to_bbox(tracker)
                for d_idx, det_bbox in enumerate(det_bboxes):
                    cost_matrix[t_idx, d_idx] = -self.iou(pred_bbox, det_bbox)
            
            # Hungarian assignment
            row_indices, col_indices = linear_sum_assignment(cost_matrix)
            
            matched = set()
            for t_idx, d_idx in zip(row_indices, col_indices):
                if -cost_matrix[t_idx, d_idx] >= self.iou_threshold:
                    self.trackers[t_idx].update(det_bboxes[d_idx])
                    matched.add(d_idx)
            
            # Create new trackers for unmatched detections
            for d_idx, det_bbox in enumerate(det_bboxes):
                if d_idx not in matched:
                    new_tracker = PinholeKalmanTracker(
                        self.focal_length, self.real_height, self.dt
                    )
                    new_tracker.initialize(det_bbox, self.next_id)
                    self.next_id += 1
                    self.trackers.append(new_tracker)
        else:
            # No existing trackers, create new ones
            for det_bbox in det_bboxes:
                new_tracker = PinholeKalmanTracker(
                    self.focal_length, self.real_height, self.dt
                )
                new_tracker.initialize(det_bbox, self.next_id)
                self.next_id += 1
                self.trackers.append(new_tracker)
        
        # Remove dead trackers
        self.trackers = [t for t in self.trackers 
                        if t.time_since_update < self.max_age]
        
        # Return confirmed tracks
        return [t.get_state() for t in self.trackers 
               if t.hits >= self.min_hits]
```

### 4.3 KITTI Data Loader

```python
# src/kitti_loader.py
"""KITTI Tracking Dataset Loader"""

import os
import numpy as np
from pathlib import Path

class KITTITrackingLoader:
    """Load KITTI Tracking dataset sequences."""
    
    def __init__(self, base_path, sequence_id=0, split='training'):
        """
        Args:
            base_path: Path to KITTI tracking folder
            sequence_id: Sequence number (0-20 for training)
            split: 'training' or 'testing'
        """
        self.base_path = Path(base_path)
        self.sequence_id = sequence_id
        self.split = split
        self.seq_str = f'{sequence_id:04d}'
        
        # Paths
        self.image_dir = self.base_path / split / 'image_02' / self.seq_str
        self.calib_file = self.base_path / split / 'calib' / f'{self.seq_str}.txt'
        self.label_file = self.base_path / split / 'label_02' / f'{self.seq_str}.txt'
        self.oxts_dir = self.base_path / split / 'oxts' / self.seq_str
        
        # Load calibration
        self.calib = self.load_calibration()
        
        # Load labels if training
        self.labels = {}
        if split == 'training' and self.label_file.exists():
            self.labels = self.load_labels()
            
        # Load ego-motion if available
        self.oxts = {}
        if self.oxts_dir.exists():
            self.oxts = self.load_oxts()
            
        # Count frames
        self.num_frames = len(list(self.image_dir.glob('*.png')))
        
    def load_calibration(self):
        """Load camera calibration matrices."""
        calib = {}
        with open(self.calib_file, 'r') as f:
            for line in f:
                if ':' in line:
                    key, value = line.split(':', 1)
                    calib[key.strip()] = np.array([float(x) for x in value.split()])
        
        # Extract camera 2 intrinsic matrix (3x4 projection matrix)
        P2 = calib['P2'].reshape(3, 4)
        
        # Focal length (fx from P2)
        calib['focal_length'] = P2[0, 0]
        calib['cx'] = P2[0, 2]
        calib['cy'] = P2[1, 2]
        calib['P2'] = P2
        
        return calib
    
    def load_labels(self):
        """
        Load ground truth labels.
        
        Returns:
            dict: {frame_id: [{track_id, type, bbox, location, dimensions, rotation}]}
        """
        labels = {}
        with open(self.label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                frame_id = int(parts[0])
                track_id = int(parts[1])
                obj_type = parts[2]
                
                # Skip non-vehicle classes for speed estimation
                if obj_type not in ['Car', 'Van', 'Truck']:
                    continue
                
                truncated = float(parts[3])
                occluded = int(parts[4])
                alpha = float(parts[5])
                
                # 2D bounding box (left, top, right, bottom)
                bbox = [float(parts[6]), float(parts[7]), 
                       float(parts[8]), float(parts[9])]
                
                # 3D dimensions (height, width, length)
                dimensions = [float(parts[10]), float(parts[11]), float(parts[12])]
                
                # 3D location (x, y, z) in camera coordinates
                location = [float(parts[13]), float(parts[14]), float(parts[15])]
                
                # Rotation around Y-axis
                rotation_y = float(parts[16])
                
                if frame_id not in labels:
                    labels[frame_id] = []
                    
                labels[frame_id].append({
                    'track_id': track_id,
                    'type': obj_type,
                    'truncated': truncated,
                    'occluded': occluded,
                    'bbox': bbox,
                    'dimensions': dimensions,  # H, W, L
                    'location': location,       # X, Y, Z in camera coords
                    'depth': location[2],       # Z = depth
                    'rotation_y': rotation_y
                })
                
        return labels
    
    def load_oxts(self):
        """
        Load GPS/IMU ego-motion data.
        
        Returns:
            dict: {frame_id: {lat, lon, alt, vn, ve, vf, vl, vu, ...}}
        """
        oxts = {}
        oxts_files = sorted(self.oxts_dir.glob('*.txt'))
        
        for frame_id, oxts_file in enumerate(oxts_files):
            with open(oxts_file, 'r') as f:
                values = [float(x) for x in f.read().strip().split()]
                
            # Key values for ego-motion compensation
            oxts[frame_id] = {
                'lat': values[0],
                'lon': values[1],
                'alt': values[2],
                'roll': values[3],
                'pitch': values[4],
                'yaw': values[5],
                'vn': values[6],   # Velocity north (m/s)
                've': values[7],   # Velocity east (m/s)
                'vf': values[8],   # Velocity forward (m/s) - ego speed
                'vl': values[9],   # Velocity left (m/s)
                'vu': values[10],  # Velocity up (m/s)
            }
            
        return oxts
    
    def get_image_path(self, frame_id):
        """Get path to image file."""
        return str(self.image_dir / f'{frame_id:06d}.png')
    
    def get_ground_truth(self, frame_id):
        """Get ground truth for a frame."""
        return self.labels.get(frame_id, [])
    
    def get_ego_velocity(self, frame_id):
        """Get ego vehicle velocity (m/s)."""
        if frame_id in self.oxts:
            return self.oxts[frame_id]['vf']
        return 0.0
    
    def compute_gt_velocity(self, track_id, frame_id, dt=0.1):
        """
        Compute ground truth velocity by differentiating 3D position.
        
        V_gt = dP/dt
        """
        if frame_id < 1:
            return None
            
        # Find track in current and previous frame
        curr_objs = self.labels.get(frame_id, [])
        prev_objs = self.labels.get(frame_id - 1, [])
        
        curr_obj = next((o for o in curr_objs if o['track_id'] == track_id), None)
        prev_obj = next((o for o in prev_objs if o['track_id'] == track_id), None)
        
        if curr_obj is None or prev_obj is None:
            return None
            
        # Position difference
        dX = curr_obj['location'][0] - prev_obj['location'][0]
        dY = curr_obj['location'][1] - prev_obj['location'][1]
        dZ = curr_obj['location'][2] - prev_obj['location'][2]
        
        # Velocity
        V = np.array([dX/dt, dY/dt, dZ/dt])
        
        # Compensate for ego-motion
        ego_v = self.get_ego_velocity(frame_id)
        V[2] += ego_v  # Add ego forward velocity to relative Z velocity
        
        return {
            'Vx': V[0],
            'Vy': V[1],
            'Vz': V[2],
            'speed': np.linalg.norm(V)
        }
    
    def __len__(self):
        return self.num_frames
    
    def __iter__(self):
        for frame_id in range(self.num_frames):
            yield {
                'frame_id': frame_id,
                'image_path': self.get_image_path(frame_id),
                'ground_truth': self.get_ground_truth(frame_id),
                'ego_velocity': self.get_ego_velocity(frame_id)
            }
```

### 4.4 Main Pipeline

```python
# main.py
"""
Main pipeline for Monocular Object Tracking and Speed Estimation
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.kalman_tracker import MultiObjectKalmanTracker
from src.kitti_loader import KITTITrackingLoader


def run_pipeline(kitti_path, sequence_id=0, output_dir='outputs'):
    """
    Run the complete tracking and speed estimation pipeline.
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load KITTI sequence
    print(f"Loading KITTI sequence {sequence_id:04d}...")
    loader = KITTITrackingLoader(kitti_path, sequence_id)
    focal_length = loader.calib['focal_length']
    print(f"Focal length: {focal_length:.2f} pixels")
    print(f"Number of frames: {len(loader)}")
    
    # Load YOLOv8 model (pre-trained on KITTI or COCO)
    print("Loading YOLOv8 detector...")
    model = YOLO('yolov8n.pt')  # Or your KITTI-trained model
    
    # Initialize multi-object Kalman tracker
    tracker = MultiObjectKalmanTracker(
        focal_length=focal_length,
        real_height=1.5,  # Average car height
        dt=0.1,           # 10 Hz
        max_age=30,
        min_hits=3
    )
    
    # Storage for results
    results = []
    video_frames = []
    
    # Process each frame
    for frame_data in tqdm(loader, desc="Processing frames"):
        frame_id = frame_data['frame_id']
        image_path = frame_data['image_path']
        gt_objects = frame_data['ground_truth']
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            continue
            
        # Run YOLO detection
        detections_raw = model(image, verbose=False)[0]
        
        # Filter for vehicles (class 2=car, 5=bus, 7=truck in COCO)
        vehicle_classes = [2, 5, 7]
        detections = []
        for box in detections_raw.boxes:
            if int(box.cls) in vehicle_classes and float(box.conf) > 0.5:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf)
                cls = int(box.cls)
                detections.append([x1, y1, x2, y2, conf, cls])
        
        # Update Kalman tracker
        tracks = tracker.update(detections)
        
        # Collect results and visualize
        frame_results = {
            'frame_id': frame_id,
            'tracks': [],
            'ground_truth': gt_objects
        }
        
        # Draw on image
        vis_image = image.copy()
        
        for track in tracks:
            track_id = track['track_id']
            Z = track['Z']
            speed_kmph = track['speed_kmph']
            
            # Find matching ground truth
            gt_match = None
            for gt in gt_objects:
                if abs(gt['depth'] - Z) < 5:  # Within 5m
                    gt_match = gt
                    break
            
            # Compute velocity error if GT available
            velocity_error = None
            if gt_match:
                gt_vel = loader.compute_gt_velocity(
                    gt_match['track_id'], frame_id
                )
                if gt_vel:
                    velocity_error = abs(track['speed_mps'] - gt_vel['speed'])
            
            frame_results['tracks'].append({
                'track_id': track_id,
                'depth_est': Z,
                'speed_est_mps': track['speed_mps'],
                'speed_est_kmph': speed_kmph,
                'velocity_error': velocity_error,
                'gt_match': gt_match
            })
            
            # Visualize
            cx, cy = int(track['x']), int(track['y'])
            h_approx = int((focal_length * 1.5) / Z)
            w_approx = int(h_approx * 1.5)
            
            x1 = int(cx - w_approx/2)
            y1 = int(cy - h_approx/2)
            x2 = int(cx + w_approx/2)
            y2 = int(cy + h_approx/2)
            
            # Draw bounding box
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw info text
            info = f"ID:{track_id} D:{Z:.1f}m V:{speed_kmph:.1f}km/h"
            cv2.putText(vis_image, info, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        results.append(frame_results)
        video_frames.append(vis_image)
        
        # Show frame (optional)
        # cv2.imshow('Tracking', vis_image)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break
    
    cv2.destroyAllWindows()
    
    # Save video
    print("Saving output video...")
    if video_frames:
        h, w = video_frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_out = cv2.VideoWriter(
            str(output_path / f'tracking_seq{sequence_id:04d}.mp4'),
            fourcc, 10, (w, h)
        )
        for frame in video_frames:
            video_out.write(frame)
        video_out.release()
    
    # Compute metrics
    compute_metrics(results, output_path, sequence_id)
    
    return results


def compute_metrics(results, output_path, sequence_id):
    """Compute and save evaluation metrics."""
    
    depth_errors = []
    velocity_errors = []
    
    for frame_result in results:
        for track in frame_result['tracks']:
            if track['gt_match']:
                # Depth error
                depth_err = abs(track['depth_est'] - track['gt_match']['depth'])
                depth_errors.append(depth_err)
                
                # Velocity error
                if track['velocity_error'] is not None:
                    velocity_errors.append(track['velocity_error'])
    
    # Compute statistics
    if depth_errors:
        depth_rmse = np.sqrt(np.mean(np.array(depth_errors)**2))
        depth_mae = np.mean(depth_errors)
    else:
        depth_rmse = depth_mae = float('nan')
        
    if velocity_errors:
        vel_rmse = np.sqrt(np.mean(np.array(velocity_errors)**2))
        vel_mae = np.mean(velocity_errors)
    else:
        vel_rmse = vel_mae = float('nan')
    
    print("\n" + "="*50)
    print(f"EVALUATION METRICS - Sequence {sequence_id:04d}")
    print("="*50)
    print(f"Depth Estimation:")
    print(f"  - RMSE: {depth_rmse:.3f} m")
    print(f"  - MAE:  {depth_mae:.3f} m")
    print(f"Speed Estimation:")
    print(f"  - RMSE: {vel_rmse:.3f} m/s")
    print(f"  - MAE:  {vel_mae:.3f} m/s")
    print("="*50)
    
    # Save metrics
    with open(output_path / f'metrics_seq{sequence_id:04d}.txt', 'w') as f:
        f.write(f"Sequence: {sequence_id:04d}\n")
        f.write(f"Depth RMSE: {depth_rmse:.4f} m\n")
        f.write(f"Depth MAE: {depth_mae:.4f} m\n")
        f.write(f"Velocity RMSE: {vel_rmse:.4f} m/s\n")
        f.write(f"Velocity MAE: {vel_mae:.4f} m/s\n")
    
    # Plot error distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    if depth_errors:
        axes[0].hist(depth_errors, bins=30, edgecolor='black')
        axes[0].set_xlabel('Depth Error (m)')
        axes[0].set_ylabel('Count')
        axes[0].set_title(f'Depth Error Distribution\nRMSE={depth_rmse:.2f}m')
        axes[0].axvline(depth_mae, color='r', linestyle='--', 
                       label=f'MAE={depth_mae:.2f}m')
        axes[0].legend()
    
    if velocity_errors:
        axes[1].hist(velocity_errors, bins=30, edgecolor='black')
        axes[1].set_xlabel('Velocity Error (m/s)')
        axes[1].set_ylabel('Count')
        axes[1].set_title(f'Velocity Error Distribution\nRMSE={vel_rmse:.2f}m/s')
        axes[1].axvline(vel_mae, color='r', linestyle='--',
                       label=f'MAE={vel_mae:.2f}m/s')
        axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_path / f'error_distribution_seq{sequence_id:04d}.png',
               dpi=150)
    plt.close()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--kitti_path', type=str, required=True,
                       help='Path to KITTI tracking folder')
    parser.add_argument('--sequence', type=int, default=0,
                       help='Sequence ID (0-20)')
    parser.add_argument('--output', type=str, default='outputs',
                       help='Output directory')
    args = parser.parse_args()
    
    results = run_pipeline(args.kitti_path, args.sequence, args.output)
```

---

## Part 5: Quick Start Commands

### Step 1: Setup Environment (15 min)
```bash
# Create project
mkdir -p ~/tracking_project && cd ~/tracking_project

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install numpy opencv-python matplotlib scipy filterpy tqdm pandas
pip install ultralytics torch torchvision
```

### Step 2: Download Data (30 min, depends on internet)
```bash
# Create data directory
mkdir -p data/KITTI/tracking
cd data/KITTI/tracking

# Download KITTI tracking (requires registration)
# Visit: https://www.cvlibs.net/datasets/kitti/eval_tracking.php
# Download and extract:
# - data_tracking_image_2.zip
# - data_tracking_calib.zip  
# - data_tracking_label_2.zip
# - data_tracking_oxts.zip

# Extract all
unzip '*.zip'
```

### Step 3: Run Pipeline
```bash
cd ~/tracking_project

# Run on sequence 0
python main.py --kitti_path data/KITTI/tracking --sequence 0 --output outputs

# Check results
ls outputs/
# - tracking_seq0000.mp4
# - metrics_seq0000.txt
# - error_distribution_seq0000.png
```

---

## Part 6: Key Parameters to Tune

| Parameter | Default | Range | Effect |
|-----------|---------|-------|--------|
| `real_height` | 1.5m | 1.4-1.8m | Affects depth scale |
| `R_base[0]` | 2.0 | 0.5-10 | Depth measurement trust |
| `Q[1,1]` | 0.5 | 0.1-2.0 | Velocity smoothness |
| `Z_ref` | 25m | 15-40m | Adaptive R reference |
| `dt` | 0.1s | 0.1s (fixed) | KITTI frame rate |
| `max_age` | 30 | 10-50 | Track persistence |
| `min_hits` | 3 | 2-5 | Track confirmation |
| `iou_threshold` | 0.3 | 0.2-0.5 | Association strictness |

---

## Part 7: Expected Results

For KITTI Sequence 0000:
- **Depth RMSE:** 2-5 meters (depending on tuning)
- **Velocity MAE:** 1-3 m/s
- **Tracking Accuracy:** 70-85% (with simple IoU association)

---

## Part 8: Report Outline

1. **Introduction**
   - Problem statement: Monocular speed estimation
   - Motivation: Control theory approach vs pure ML

2. **Methodology**
   - Pinhole camera model derivation
   - Kalman Filter state-space formulation
   - Adaptive measurement covariance justification

3. **Implementation**
   - System architecture diagram
   - YOLOv8 perception module
   - Temporal geometric state estimator

4. **Results**
   - Depth estimation accuracy (RMSE, MAE)
   - Velocity estimation accuracy
   - Visualization of tracking

5. **Discussion**
   - Effect of adaptive R
   - Limitations (occlusion, long range)
   - Comparison with ground truth

6. **Conclusion**
   - Achieved control-theoretic fusion
   - Future work: EKF, sensor fusion

---

## References

1. KITTI Vision Benchmark Suite: www.cvlibs.net/datasets/kitti
2. Kalman Filter (1960): R.E. Kalman, "A New Approach to Linear Filtering..."
3. YOLOv8: Ultralytics (2023)
4. DeepSORT: Wojke et al. (2017) "Simple Online and Realtime Tracking..."
