"""
KITTI Tracking Dataset Loader

Loads and parses the KITTI Multi-Object Tracking dataset, including:
- Sequential images (image_02)
- Camera calibration matrices (calib)
- Ground truth labels with 3D positions (label_02)
- GPS/IMU ego-motion data (oxts)

KITTI Tracking Dataset Structure:
tracking/
├── training/
│   ├── image_02/0000/000000.png, ...
│   ├── label_02/0000.txt, ...
│   ├── calib/0000.txt, ...
│   └── oxts/0000/000000.txt, ...
└── testing/
    └── ...

Author: [Your Name]
Course: Advanced System Modeling - Control Systems Engineering
"""

import os
import numpy as np
from pathlib import Path
import cv2


class KITTITrackingLoader:
    """
    Load and parse KITTI Tracking dataset sequences.
    
    Provides access to:
    - Image sequences for each tracking sequence
    - Camera calibration (focal length, principal point)
    - Ground truth 3D object annotations
    - GPS/IMU ego-motion data for velocity compensation
    """
    
    # Average dimensions for different vehicle classes (H, W, L in meters)
    VEHICLE_DIMENSIONS = {
        'Car': {'height': 1.52, 'width': 1.63, 'length': 3.88},
        'Van': {'height': 2.07, 'width': 1.91, 'length': 5.08},
        'Truck': {'height': 2.84, 'width': 2.52, 'length': 10.14},
        'Pedestrian': {'height': 1.76, 'width': 0.66, 'length': 0.84},
        'Cyclist': {'height': 1.73, 'width': 0.60, 'length': 1.76},
    }
    
    def __init__(self, base_path, sequence_id=0, split='training'):
        """
        Initialize KITTI Tracking loader.
        
        Args:
            base_path (str): Path to KITTI tracking folder
            sequence_id (int): Sequence number (0-20 for training)
            split (str): 'training' or 'testing'
        """
        self.base_path = Path(base_path)
        self.sequence_id = sequence_id
        self.split = split
        self.seq_str = f'{sequence_id:04d}'
        
        # Define paths
        self.image_dir = self.base_path / split / 'image_02' / self.seq_str
        self.calib_file = self.base_path / split / 'calib' / f'{self.seq_str}.txt'
        self.label_file = self.base_path / split / 'label_02' / f'{self.seq_str}.txt'
        self.oxts_dir = self.base_path / split / 'oxts' / self.seq_str
        
        # Validate paths
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        
        # Load calibration
        self.calib = self._load_calibration()
        
        # Load ground truth labels (training only)
        self.labels = {}
        if split == 'training' and self.label_file.exists():
            self.labels = self._load_labels()
        
        # Load ego-motion data
        self.oxts = {}
        if self.oxts_dir.exists():
            self.oxts = self._load_oxts()
        
        # Count frames
        self.num_frames = len(list(self.image_dir.glob('*.png')))
        
        print(f"Loaded KITTI sequence {self.seq_str}:")
        print(f"  - Frames: {self.num_frames}")
        print(f"  - Focal length: {self.calib['focal_length']:.2f} px")
        print(f"  - Labels available: {len(self.labels) > 0}")
        print(f"  - OXTS available: {len(self.oxts) > 0}")
        
    def _load_calibration(self):
        """
        Load camera calibration matrices from KITTI format.
        
        KITTI Calibration Format:
        - P0: 3x4 projection matrix for camera 0 (grayscale left)
        - P1: 3x4 projection matrix for camera 1 (grayscale right)
        - P2: 3x4 projection matrix for camera 2 (color left) << WE USE THIS
        - P3: 3x4 projection matrix for camera 3 (color right)
        - R_rect: 3x3 rectifying rotation
        - Tr_velo_cam: 3x4 transform from velodyne to camera
        - Tr_imu_velo: 3x4 transform from IMU to velodyne
        
        P2 = [fx  0  cx  Tx]
             [0  fy  cy  Ty]
             [0   0   1  Tz]
             
        Returns:
            dict: Calibration parameters including focal_length, cx, cy
        """
        calib = {}
        
        if not self.calib_file.exists():
            # Return default KITTI calibration if file missing
            print(f"Warning: Calibration file not found, using defaults")
            return {
                'focal_length': 721.5377,
                'cx': 609.5593,
                'cy': 172.8540,
                'P2': np.eye(3, 4) * 721.5377
            }
        
        with open(self.calib_file, 'r') as f:
            for line in f:
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip()
                    values = [float(x) for x in value.strip().split()]
                    
                    if key in ['P0', 'P1', 'P2', 'P3']:
                        calib[key] = np.array(values).reshape(3, 4)
                    elif key == 'R_rect':
                        calib[key] = np.array(values).reshape(3, 3)
                    elif key in ['Tr_velo_cam', 'Tr_imu_velo']:
                        calib[key] = np.array(values).reshape(3, 4)
        
        # Extract camera 2 (color left) intrinsics
        P2 = calib.get('P2', np.eye(3, 4) * 721.5377)
        
        calib['focal_length'] = P2[0, 0]  # fx
        calib['fy'] = P2[1, 1]            # fy
        calib['cx'] = P2[0, 2]            # principal point x
        calib['cy'] = P2[1, 2]            # principal point y
        calib['baseline'] = -P2[0, 3] / P2[0, 0] if P2[0, 0] != 0 else 0.54  # stereo baseline
        
        return calib
    
    def _load_labels(self):
        """
        Load ground truth labels from KITTI format.
        
        KITTI Label Format (each line):
        frame track_id type truncated occluded alpha bbox(x1,y1,x2,y2) 
        dimensions(h,w,l) location(x,y,z) rotation_y [score]
        
        Example:
        0 0 Car 0.0 0 -1.57 587.01 173.33 614.12 200.12 1.65 1.67 3.64 -0.65 1.71 46.70 -1.59
        
        Returns:
            dict: {frame_id: [list of object annotations]}
        """
        labels = {}
        
        with open(self.label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 17:
                    continue
                
                frame_id = int(parts[0])
                track_id = int(parts[1])
                obj_type = parts[2]
                
                # Filter out DontCare and non-vehicle classes
                if obj_type == 'DontCare':
                    continue
                
                truncated = float(parts[3])   # 0-1: truncation ratio
                occluded = int(parts[4])       # 0-3: occlusion level
                alpha = float(parts[5])        # observation angle
                
                # 2D bounding box in image coordinates
                bbox = [
                    float(parts[6]),   # x1 (left)
                    float(parts[7]),   # y1 (top)
                    float(parts[8]),   # x2 (right)
                    float(parts[9])    # y2 (bottom)
                ]
                
                # 3D dimensions (height, width, length) in meters
                dimensions = {
                    'height': float(parts[10]),
                    'width': float(parts[11]),
                    'length': float(parts[12])
                }
                
                # 3D location (x, y, z) in camera coordinates
                # Note: y is DOWN in camera frame
                location = {
                    'x': float(parts[13]),  # Right
                    'y': float(parts[14]),  # Down  
                    'z': float(parts[15])   # Forward (DEPTH)
                }
                
                # Rotation around Y-axis in camera coordinates
                rotation_y = float(parts[16])
                
                # Create annotation dict
                annotation = {
                    'track_id': track_id,
                    'type': obj_type,
                    'truncated': truncated,
                    'occluded': occluded,
                    'alpha': alpha,
                    'bbox': bbox,
                    'bbox_height': bbox[3] - bbox[1],
                    'bbox_width': bbox[2] - bbox[0],
                    'dimensions': dimensions,
                    'location': location,
                    'depth': location['z'],  # Convenience: Z is depth
                    'rotation_y': rotation_y,
                }
                
                if frame_id not in labels:
                    labels[frame_id] = []
                labels[frame_id].append(annotation)
        
        return labels
    
    def _load_oxts(self):
        """
        Load GPS/IMU (OXTS) ego-motion data.
        
        OXTS provides 30 values per frame including:
        - lat, lon, alt: GPS coordinates
        - roll, pitch, yaw: orientation
        - vn, ve: velocity north, east (GPS)
        - vf, vl, vu: velocity forward, left, up (vehicle frame)
        - ax, ay, az: acceleration
        - af, al, au: acceleration in vehicle frame
        - wx, wy, wz: angular rate
        - wf, wl, wu: angular rate in vehicle frame
        - pos_accuracy, vel_accuracy
        - navstat, numsats, posmode, velmode, orimode
        
        Returns:
            dict: {frame_id: oxts_data_dict}
        """
        oxts = {}
        
        oxts_files = sorted(self.oxts_dir.glob('*.txt'))
        
        for frame_id, oxts_file in enumerate(oxts_files):
            with open(oxts_file, 'r') as f:
                values = [float(x) for x in f.read().strip().split()]
            
            if len(values) < 11:
                continue
            
            oxts[frame_id] = {
                'lat': values[0],      # Latitude
                'lon': values[1],      # Longitude
                'alt': values[2],      # Altitude
                'roll': values[3],     # Roll (rad)
                'pitch': values[4],    # Pitch (rad)
                'yaw': values[5],      # Yaw (rad)
                'vn': values[6],       # Velocity north (m/s)
                've': values[7],       # Velocity east (m/s)
                'vf': values[8],       # Velocity FORWARD (m/s) - EGO SPEED
                'vl': values[9],       # Velocity left (m/s)
                'vu': values[10],      # Velocity up (m/s)
            }
            
            # Compute ego speed magnitude
            oxts[frame_id]['ego_speed'] = np.sqrt(
                values[6]**2 + values[7]**2  # north^2 + east^2
            )
            
        return oxts
    
    def get_image(self, frame_id):
        """
        Load image for given frame.
        
        Args:
            frame_id (int): Frame index
            
        Returns:
            np.ndarray: BGR image (OpenCV format)
        """
        image_path = self.image_dir / f'{frame_id:06d}.png'
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        return cv2.imread(str(image_path))
    
    def get_image_path(self, frame_id):
        """Get path to image file."""
        return str(self.image_dir / f'{frame_id:06d}.png')
    
    def get_ground_truth(self, frame_id):
        """
        Get ground truth annotations for a frame.
        
        Args:
            frame_id (int): Frame index
            
        Returns:
            list: List of annotation dicts
        """
        return self.labels.get(frame_id, [])
    
    def get_vehicles(self, frame_id):
        """
        Get only vehicle annotations (Car, Van, Truck).
        
        Args:
            frame_id (int): Frame index
            
        Returns:
            list: List of vehicle annotation dicts
        """
        all_objects = self.labels.get(frame_id, [])
        return [obj for obj in all_objects 
                if obj['type'] in ['Car', 'Van', 'Truck']]
    
    def get_ego_velocity(self, frame_id):
        """
        Get ego vehicle forward velocity.
        
        Args:
            frame_id (int): Frame index
            
        Returns:
            float: Forward velocity in m/s
        """
        if frame_id in self.oxts:
            return self.oxts[frame_id]['vf']
        return 0.0
    
    def get_ego_speed(self, frame_id):
        """
        Get ego vehicle total speed (magnitude).
        
        Args:
            frame_id (int): Frame index
            
        Returns:
            float: Speed magnitude in m/s
        """
        if frame_id in self.oxts:
            return self.oxts[frame_id]['ego_speed']
        return 0.0
    
    def compute_gt_velocity(self, track_id, frame_id, dt=0.1):
        """
        Compute ground truth object velocity by differentiating 3D position.
        
        V_gt = (P[t] - P[t-1]) / dt
        
        Also compensates for ego-motion to get absolute object velocity.
        
        Args:
            track_id (int): Object track ID
            frame_id (int): Current frame index
            dt (float): Time step (0.1s for 10Hz KITTI)
            
        Returns:
            dict: Velocity components or None if not computable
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
        
        # Position difference in camera coordinates
        dX = curr_obj['location']['x'] - prev_obj['location']['x']
        dY = curr_obj['location']['y'] - prev_obj['location']['y']
        dZ = curr_obj['location']['z'] - prev_obj['location']['z']
        
        # Relative velocity (in camera frame)
        Vx_rel = dX / dt
        Vy_rel = dY / dt
        Vz_rel = dZ / dt  # Radial velocity
        
        # Ego velocity compensation
        # The observed velocity is: V_rel = V_object - V_ego
        # So: V_object = V_rel + V_ego
        ego_vf = self.get_ego_velocity(frame_id)
        
        # In camera frame, forward is Z-axis
        Vz_abs = Vz_rel + ego_vf  # Add ego velocity to get absolute
        
        # Compute total speed
        speed_rel = np.sqrt(Vx_rel**2 + Vy_rel**2 + Vz_rel**2)
        speed_abs = np.sqrt(Vx_rel**2 + Vy_rel**2 + Vz_abs**2)
        
        return {
            'Vx_rel': Vx_rel,
            'Vy_rel': Vy_rel,
            'Vz_rel': Vz_rel,      # Relative radial velocity
            'Vz_abs': Vz_abs,      # Absolute radial velocity
            'speed_rel': speed_rel,
            'speed_abs': speed_abs,
            'ego_velocity': ego_vf
        }
    
    def get_focal_length(self):
        """Get camera focal length in pixels."""
        return self.calib['focal_length']
    
    def get_principal_point(self):
        """Get camera principal point (cx, cy)."""
        return self.calib['cx'], self.calib['cy']
    
    def get_real_height(self, obj_type='Car'):
        """
        Get average real-world height for object type.
        
        Args:
            obj_type (str): Object class name
            
        Returns:
            float: Average height in meters
        """
        return self.VEHICLE_DIMENSIONS.get(obj_type, {'height': 1.5})['height']
    
    def __len__(self):
        """Return number of frames in sequence."""
        return self.num_frames
    
    def __getitem__(self, frame_id):
        """Get frame data by index."""
        return {
            'frame_id': frame_id,
            'image': self.get_image(frame_id),
            'image_path': self.get_image_path(frame_id),
            'ground_truth': self.get_ground_truth(frame_id),
            'vehicles': self.get_vehicles(frame_id),
            'ego_velocity': self.get_ego_velocity(frame_id)
        }
    
    def __iter__(self):
        """Iterate through all frames."""
        for frame_id in range(self.num_frames):
            yield {
                'frame_id': frame_id,
                'image_path': self.get_image_path(frame_id),
                'ground_truth': self.get_ground_truth(frame_id),
                'vehicles': self.get_vehicles(frame_id),
                'ego_velocity': self.get_ego_velocity(frame_id)
            }


def download_instructions():
    """Print instructions for downloading KITTI tracking dataset."""
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║              KITTI TRACKING DATASET DOWNLOAD                   ║
    ╠════════════════════════════════════════════════════════════════╣
    ║                                                                ║
    ║  1. Go to: https://www.cvlibs.net/datasets/kitti/eval_tracking.php
    ║                                                                ║
    ║  2. Register for an account (free)                             ║
    ║                                                                ║
    ║  3. Download these files:                                      ║
    ║     - data_tracking_image_2.zip (11 GB) - Left color images    ║
    ║     - data_tracking_calib.zip - Calibration matrices           ║
    ║     - data_tracking_label_2.zip - Ground truth labels          ║
    ║     - data_tracking_oxts.zip - GPS/IMU data                    ║
    ║                                                                ║
    ║  4. Extract all to: tracking/                                  ║
    ║                                                                ║
    ║  Expected structure:                                           ║
    ║    tracking/                                                   ║
    ║    ├── training/                                               ║
    ║    │   ├── image_02/                                           ║
    ║    │   ├── label_02/                                           ║
    ║    │   ├── calib/                                              ║
    ║    │   └── oxts/                                               ║
    ║    └── testing/                                                ║
    ║                                                                ║
    ╚════════════════════════════════════════════════════════════════╝
    """)


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        download_instructions()
        print("\nUsage: python kitti_loader.py <path_to_kitti_tracking>")
        sys.exit(0)
    
    # Test loader
    kitti_path = sys.argv[1]
    
    print(f"Loading KITTI from: {kitti_path}")
    
    try:
        loader = KITTITrackingLoader(kitti_path, sequence_id=0)
        
        # Test frame loading
        print(f"\nSequence has {len(loader)} frames")
        
        # Check first frame
        frame_data = loader[0]
        print(f"\nFrame 0:")
        print(f"  Image shape: {frame_data['image'].shape}")
        print(f"  Vehicles: {len(frame_data['vehicles'])}")
        print(f"  Ego velocity: {frame_data['ego_velocity']:.2f} m/s")
        
        # Show first few vehicles
        for obj in frame_data['vehicles'][:3]:
            print(f"\n  {obj['type']} (ID: {obj['track_id']}):")
            print(f"    Depth: {obj['depth']:.2f} m")
            print(f"    BBox: {obj['bbox']}")
            print(f"    BBox height: {obj['bbox_height']:.1f} px")
        
        print("\nKITTI loader test successful!")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        download_instructions()
