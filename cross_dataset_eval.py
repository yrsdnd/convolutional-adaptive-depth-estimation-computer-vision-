"""
================================================================================
CROSS-DATASET EVALUATION: Test KITTI-trained model on nuScenes
================================================================================

This script tests if our Adaptive TBD-Net generalizes to a completely different
camera setup (nuScenes) without any retraining.

SETUP INSTRUCTIONS:
==================

1. Download nuScenes mini from Kaggle (smaller, easier):
   https://www.kaggle.com/datasets/aadimator/nuscenes-mini
   
   OR from official site (requires account):
   wget https://www.nuscenes.org/data/v1.0-mini.tgz
   
2. Extract to: ~/Desktop/nuscenes/
   The folder structure should be:
   ~/Desktop/nuscenes/
   ├── samples/
   ├── sweeps/
   ├── maps/
   └── v1.0-mini/

3. Install nuscenes-devkit:
   pip install nuscenes-devkit

4. Run this script:
   python cross_dataset_eval.py

================================================================================
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Check if nuscenes is installed
try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.data_classes import Box
    from pyquaternion import Quaternion
    NUSCENES_AVAILABLE = True
except ImportError:
    NUSCENES_AVAILABLE = False
    print("="*70)
    print("nuscenes-devkit not installed!")
    print("Run: pip install nuscenes-devkit pyquaternion")
    print("="*70)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==============================================================================
# CAMERA PARAMETERS
# ==============================================================================
CAMERA_PARAMS = {
    'KITTI': {
        'focal_length': 721.5,      # pixels
        'image_width': 1242,
        'image_height': 375,
        'camera_height': 1.65,      # meters from ground
        'vehicle_height': 1.52,     # assumed car height
    },
    'nuScenes': {
        'focal_length': 1266.4,     # CAM_FRONT typical
        'image_width': 1600,
        'image_height': 900,
        'camera_height': 1.50,      # Renault Zoe is lower
        'vehicle_height': 1.52,     # same assumption
    }
}


# ==============================================================================
# ADAPTIVE TBD-NET MODEL (Same as training)
# ==============================================================================
class AdaptiveTBDNet(nn.Module):
    """Camera-conditioned TBD-Net - Same architecture as training."""
    
    def __init__(self, input_dim=14, hidden=128, camera_dim=4):
        super().__init__()
        
        self.camera_encoder = nn.Sequential(
            nn.Linear(camera_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
        )
        
        self.film_gamma = nn.Linear(32, 64)
        self.film_beta = nn.Linear(32, 64)
        
        self.conv1 = nn.Conv1d(64, hidden, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.conv3 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.bn3 = nn.BatchNorm1d(hidden)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.15)
        
        self.depth_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
        
        self.velocity_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
        
        self.uncertainty_head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Softplus(),
        )
    
    def forward(self, features, pinhole_depths, camera_params):
        B, T, _ = features.shape
        
        cam_embed = self.camera_encoder(camera_params)
        gamma = self.film_gamma(cam_embed).unsqueeze(1)
        beta = self.film_beta(cam_embed).unsqueeze(1)
        
        h = self.encoder(features)
        h = gamma * h + beta
        
        h = h.transpose(1, 2)
        h1 = self.dropout(self.relu(self.bn1(self.conv1(h))))
        h2 = self.dropout(self.relu(self.bn2(self.conv2(h1)))) + h1
        h3 = self.relu(self.bn3(self.conv3(h2))) + h2
        h = h3.transpose(1, 2)
        
        depth_correction = self.depth_head(h).squeeze(-1)
        depth_correction = torch.tanh(depth_correction) * 15
        
        depths = pinhole_depths + depth_correction
        depths = torch.clamp(depths, min=1.0, max=150.0)
        
        velocities = self.velocity_head(h).squeeze(-1)
        velocities = torch.tanh(velocities) * 30
        
        uncertainty = self.uncertainty_head(h).squeeze(-1) + 0.1
        
        return depths, velocities, uncertainty


# ==============================================================================
# NUSCENES DATA LOADER
# ==============================================================================
class NuScenesLoader:
    """Load tracking data from nuScenes mini dataset."""
    
    def __init__(self, dataroot, version='v1.0-mini'):
        print(f"Loading nuScenes {version}...")
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
        print(f"  Scenes: {len(self.nusc.scene)}")
        print(f"  Samples: {len(self.nusc.sample)}")
        
    def get_camera_intrinsics(self, sample_token, camera='CAM_FRONT'):
        """Get camera intrinsics for a sample."""
        sample = self.nusc.get('sample', sample_token)
        cam_token = sample['data'][camera]
        cam_data = self.nusc.get('sample_data', cam_token)
        
        # Get calibration
        calib = self.nusc.get('calibrated_sensor', cam_data['calibrated_sensor_token'])
        intrinsic = np.array(calib['camera_intrinsic'])
        
        return {
            'focal_x': intrinsic[0, 0],
            'focal_y': intrinsic[1, 1],
            'cx': intrinsic[0, 2],
            'cy': intrinsic[1, 2],
        }
    
    def get_tracks(self, min_track_length=5):
        """
        Extract vehicle tracks with bounding boxes and depths.
        
        Returns:
            List of tracks, each track is a list of frames with:
            - bbox: [x1, y1, x2, y2]
            - depth: distance to object center
            - intrinsics: camera parameters
        """
        print("\nExtracting vehicle tracks...")
        
        # Group annotations by instance
        instance_annotations = defaultdict(list)
        
        for sample in self.nusc.sample:
            sample_token = sample['token']
            
            # Get front camera data
            cam_token = sample['data']['CAM_FRONT']
            cam_data = self.nusc.get('sample_data', cam_token)
            
            # Get calibration
            calib = self.nusc.get('calibrated_sensor', cam_data['calibrated_sensor_token'])
            intrinsic = np.array(calib['camera_intrinsic'])
            
            # Get ego pose
            ego_pose = self.nusc.get('ego_pose', cam_data['ego_pose_token'])
            
            # Get image dimensions
            img_width, img_height = 1600, 900  # nuScenes standard
            
            # Process each annotation
            for ann_token in sample['anns']:
                ann = self.nusc.get('sample_annotation', ann_token)
                
                # Filter to vehicles only
                if not ann['category_name'].startswith('vehicle.'):
                    continue
                if 'car' not in ann['category_name'] and 'truck' not in ann['category_name']:
                    continue
                
                instance_token = ann['instance_token']
                
                # Get 3D box
                box = Box(ann['translation'], ann['size'], Quaternion(ann['rotation']))
                
                # Transform to camera frame
                # 1. Global to ego
                box.translate(-np.array(ego_pose['translation']))
                box.rotate(Quaternion(ego_pose['rotation']).inverse)
                
                # 2. Ego to camera
                box.translate(-np.array(calib['translation']))
                box.rotate(Quaternion(calib['rotation']).inverse)
                
                # Check if in front of camera
                if box.center[2] <= 0:
                    continue
                
                # Project to 2D
                corners_3d = box.corners()  # 3x8
                corners_2d = self._project_to_image(corners_3d, intrinsic)
                
                if corners_2d is None:
                    continue
                
                # Get 2D bounding box
                x1 = max(0, np.min(corners_2d[0]))
                y1 = max(0, np.min(corners_2d[1]))
                x2 = min(img_width, np.max(corners_2d[0]))
                y2 = min(img_height, np.max(corners_2d[1]))
                
                # Filter out boxes that are too small or outside image
                if x2 - x1 < 20 or y2 - y1 < 20:
                    continue
                if x1 >= img_width or y1 >= img_height or x2 <= 0 or y2 <= 0:
                    continue
                
                # Depth is the Z coordinate in camera frame
                depth = box.center[2]
                
                # Store annotation
                instance_annotations[instance_token].append({
                    'sample_token': sample_token,
                    'timestamp': sample['timestamp'],
                    'bbox': [x1, y1, x2, y2],
                    'depth': depth,
                    'size': ann['size'],  # [width, length, height]
                    'category': ann['category_name'],
                    'intrinsic': {
                        'focal': intrinsic[0, 0],
                        'img_width': img_width,
                        'img_height': img_height,
                    }
                })
        
        # Convert to tracks
        tracks = []
        for instance_token, annotations in instance_annotations.items():
            if len(annotations) >= min_track_length:
                # Sort by timestamp
                annotations = sorted(annotations, key=lambda x: x['timestamp'])
                tracks.append(annotations)
        
        print(f"  Found {len(tracks)} vehicle tracks with >= {min_track_length} frames")
        
        return tracks
    
    def _project_to_image(self, points_3d, intrinsic):
        """Project 3D points to 2D image coordinates."""
        # points_3d: 3xN
        if np.any(points_3d[2, :] <= 0):
            return None
        
        points_2d = intrinsic @ points_3d
        points_2d = points_2d[:2, :] / points_2d[2:3, :]
        
        return points_2d


# ==============================================================================
# EVALUATION
# ==============================================================================
def evaluate_cross_dataset(model_path, nuscenes_path):
    """Evaluate KITTI-trained model on nuScenes."""
    
    print("="*70)
    print("CROSS-DATASET EVALUATION")
    print("Model trained on: KITTI")
    print("Testing on: nuScenes")
    print("="*70)
    
    # Load model
    print(f"\nLoading model from {model_path}...")
    model = AdaptiveTBDNet(input_dim=14, hidden=128, camera_dim=4).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    print("  Model loaded successfully!")
    
    # Load nuScenes
    loader = NuScenesLoader(nuscenes_path)
    tracks = loader.get_tracks(min_track_length=10)
    
    if len(tracks) == 0:
        print("No valid tracks found!")
        return
    
    # Prepare data
    print(f"\nProcessing {len(tracks)} tracks...")
    
    all_gt = []
    all_pred = []
    all_pinhole = []
    distances = []
    
    seq_length = 10
    
    with torch.no_grad():
        for track in tracks:
            # Process in sequences of 10
            for start in range(0, len(track) - seq_length + 1, 5):
                seq = track[start:start + seq_length]
                
                # Extract features
                features = []
                depths = []
                pinhole_depths = []
                
                # Get camera params from first frame
                intrinsic = seq[0]['intrinsic']
                focal = intrinsic['focal']
                img_w = intrinsic['img_width']
                img_h = intrinsic['img_height']
                
                # Vehicle height from annotation (nuScenes provides actual size)
                vehicle_height = seq[0]['size'][2]  # height is 3rd element
                
                for frame in seq:
                    x1, y1, x2, y2 = frame['bbox']
                    h = max(y2 - y1, 1)
                    w = max(x2 - x1, 1)
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    
                    # Pinhole estimate using nuScenes camera
                    z_pin = (focal * vehicle_height) / h
                    
                    features.append([
                        h / img_h,
                        w / img_w,
                        cx / img_w,
                        cy / img_h,
                        w / h,
                        (h * w) / (img_h * img_w),
                        z_pin / 100.0,
                    ])
                    depths.append(frame['depth'])
                    pinhole_depths.append(z_pin)
                
                features = np.array(features, dtype=np.float32)
                depths = np.array(depths, dtype=np.float32)
                pinhole_depths = np.array(pinhole_depths, dtype=np.float32)
                
                # Temporal derivatives
                derivs = np.zeros_like(features)
                derivs[1:] = features[1:] - features[:-1]
                full_features = np.concatenate([features, derivs], axis=1)
                
                # Camera parameters (DIFFERENT from KITTI!)
                camera_params = np.array([
                    focal / 1000.0,        # ~1.27 (vs KITTI ~0.72)
                    img_w / 1000.0,        # ~1.6 (vs KITTI ~1.24)
                    img_h / 1000.0,        # ~0.9 (vs KITTI ~0.38)
                    vehicle_height,        # from annotation
                ], dtype=np.float32)
                
                # Convert to tensors
                feat_t = torch.FloatTensor(full_features).unsqueeze(0).to(device)
                pin_t = torch.FloatTensor(pinhole_depths).unsqueeze(0).to(device)
                cam_t = torch.FloatTensor(camera_params).unsqueeze(0).to(device)
                
                # Predict
                pred_d, _, _ = model(feat_t, pin_t, cam_t)
                
                # Collect results
                all_gt.extend(depths)
                all_pred.extend(pred_d.cpu().numpy().flatten())
                all_pinhole.extend(pinhole_depths)
                
                mean_d = depths.mean()
                if mean_d < 10:
                    distances.extend(['close'] * seq_length)
                elif mean_d < 30:
                    distances.extend(['medium'] * seq_length)
                else:
                    distances.extend(['far'] * seq_length)
    
    all_gt = np.array(all_gt)
    all_pred = np.array(all_pred)
    all_pinhole = np.array(all_pinhole)
    distances = np.array(distances)
    
    # Calculate metrics
    pred_mae = np.abs(all_pred - all_gt).mean()
    pin_mae = np.abs(all_pinhole - all_gt).mean()
    improvement = (pin_mae - pred_mae) / pin_mae * 100
    
    print(f"\n{'='*70}")
    print("CROSS-DATASET RESULTS (KITTI → nuScenes)")
    print(f"{'='*70}")
    print(f"\nTotal test points: {len(all_gt)}")
    print(f"\nPinhole MAE:        {pin_mae:.2f}m")
    print(f"Adaptive TBD-Net:   {pred_mae:.2f}m")
    print(f"Improvement:        {improvement:.1f}%")
    
    print(f"\nBy distance:")
    for dist in ['close', 'medium', 'far']:
        mask = distances == dist
        if mask.sum() > 0:
            pin_m = np.abs(all_pinhole[mask] - all_gt[mask]).mean()
            pred_m = np.abs(all_pred[mask] - all_gt[mask]).mean()
            n = mask.sum()
            imp = (pin_m - pred_m) / pin_m * 100
            print(f"  {dist.upper():8s}: Pinhole={pin_m:.2f}m, Adaptive={pred_m:.2f}m, Imp={imp:+.1f}%, n={n}")
    
    # Camera comparison
    print(f"\n{'='*70}")
    print("CAMERA PARAMETER COMPARISON")
    print(f"{'='*70}")
    print(f"{'Parameter':<20} {'KITTI':>15} {'nuScenes':>15} {'Ratio':>10}")
    print("-"*60)
    print(f"{'Focal Length (px)':<20} {CAMERA_PARAMS['KITTI']['focal_length']:>15.1f} {CAMERA_PARAMS['nuScenes']['focal_length']:>15.1f} {CAMERA_PARAMS['nuScenes']['focal_length']/CAMERA_PARAMS['KITTI']['focal_length']:>10.2f}x")
    print(f"{'Image Width (px)':<20} {CAMERA_PARAMS['KITTI']['image_width']:>15} {CAMERA_PARAMS['nuScenes']['image_width']:>15} {CAMERA_PARAMS['nuScenes']['image_width']/CAMERA_PARAMS['KITTI']['image_width']:>10.2f}x")
    print(f"{'Image Height (px)':<20} {CAMERA_PARAMS['KITTI']['image_height']:>15} {CAMERA_PARAMS['nuScenes']['image_height']:>15} {CAMERA_PARAMS['nuScenes']['image_height']/CAMERA_PARAMS['KITTI']['image_height']:>10.2f}x")
    
    return {
        'gt': all_gt,
        'pred': all_pred,
        'pinhole': all_pinhole,
        'distances': distances,
        'pred_mae': pred_mae,
        'pin_mae': pin_mae,
    }


def create_comparison_plot(results, save_path):
    """Create visualization comparing KITTI and nuScenes results."""
    
    all_gt = results['gt']
    all_pred = results['pred']
    all_pinhole = results['pinhole']
    distances = results['distances']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Cross-Dataset Evaluation: KITTI-trained Model on nuScenes', 
                 fontsize=14, fontweight='bold')
    
    colors = {'close': '#3498db', 'medium': '#e67e22', 'far': '#2ecc71'}
    
    # Pinhole scatter
    ax = axes[0, 0]
    for dist in ['close', 'medium', 'far']:
        mask = distances == dist
        if mask.sum() > 0:
            ax.scatter(all_gt[mask], all_pinhole[mask], c=colors[dist], 
                      s=20, alpha=0.6, label=dist.capitalize())
    lim = max(all_gt.max(), all_pred.max()) * 1.1
    ax.plot([0, lim], [0, lim], 'k--', lw=1.5, alpha=0.7)
    ax.set_xlabel('True Depth [m]')
    ax.set_ylabel('Predicted Depth [m]')
    pin_mae = np.abs(all_pinhole - all_gt).mean()
    ax.set_title(f'Pinhole Baseline (MAE: {pin_mae:.2f}m)')
    ax.legend()
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.grid(True, alpha=0.3)
    
    # Adaptive scatter
    ax = axes[0, 1]
    for dist in ['close', 'medium', 'far']:
        mask = distances == dist
        if mask.sum() > 0:
            ax.scatter(all_gt[mask], all_pred[mask], c=colors[dist], 
                      s=20, alpha=0.6, label=dist.capitalize())
    ax.plot([0, lim], [0, lim], 'k--', lw=1.5, alpha=0.7)
    ax.set_xlabel('True Depth [m]')
    ax.set_ylabel('Predicted Depth [m]')
    pred_mae = np.abs(all_pred - all_gt).mean()
    ax.set_title(f'Adaptive TBD-Net (MAE: {pred_mae:.2f}m)')
    ax.legend()
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.grid(True, alpha=0.3)
    
    # Error by distance
    ax = axes[1, 0]
    dists = ['Close', 'Medium', 'Far']
    pin_maes = []
    pred_maes = []
    for d in dists:
        mask = distances == d.lower()
        if mask.sum() > 0:
            pin_maes.append(np.abs(all_pinhole[mask] - all_gt[mask]).mean())
            pred_maes.append(np.abs(all_pred[mask] - all_gt[mask]).mean())
        else:
            pin_maes.append(0)
            pred_maes.append(0)
    
    x = np.arange(3)
    width = 0.35
    ax.bar(x - width/2, pin_maes, width, color='gray', label='Pinhole')
    ax.bar(x + width/2, pred_maes, width, color='#3498db', label='Adaptive')
    ax.set_xticks(x)
    ax.set_xticklabels(dists)
    ax.set_ylabel('Depth MAE [m]')
    ax.set_title('Error by Distance')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Summary text
    ax = axes[1, 1]
    ax.axis('off')
    
    improvement = (pin_mae - pred_mae) / pin_mae * 100
    
    summary = f"""
    CROSS-DATASET GENERALIZATION TEST
    {'═'*40}
    
    Training Dataset: KITTI
    Testing Dataset:  nuScenes Mini
    
    Camera Differences:
      Focal: 721 → 1266 px (+75%)
      Resolution: 1242×375 → 1600×900
      Different vehicle (VW vs Renault)
      Different locations (Germany vs Boston/Singapore)
    
    Results (NO RETRAINING):
      Pinhole MAE:  {pin_mae:.2f}m
      Adaptive MAE: {pred_mae:.2f}m
      Improvement:  {improvement:+.1f}%
    
    {'═'*40}
    
    {'✓ Model generalizes to new camera!' if improvement > 0 else '✗ Model did not generalize'}
    """
    
    ax.text(0.05, 0.95, summary, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#f0f0f0', edgecolor='gray'))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"\n✓ Saved: {save_path}")


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    # Paths
    MODEL_PATH = 'outputs/adaptive_tbd_v2.pth'
    NUSCENES_PATH = os.path.expanduser('~/Desktop/nuscenes')
    
    # Check model exists
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("Please run train_adaptive_v2.py first!")
        return
    
    # Check nuScenes exists
    if not os.path.exists(NUSCENES_PATH):
        print(f"ERROR: nuScenes not found at {NUSCENES_PATH}")
        print("\n" + "="*70)
        print("SETUP INSTRUCTIONS")
        print("="*70)
        print("""
1. Download nuScenes mini from Kaggle (easiest, ~4GB):
   https://www.kaggle.com/datasets/aadimator/nuscenes-mini
   
   Download and extract to: ~/Desktop/nuscenes/

2. OR download from official site:
   - Go to: https://www.nuscenes.org/download
   - Create account and agree to terms
   - Download "Mini" split (~4GB)
   - Extract to: ~/Desktop/nuscenes/

3. Install dependencies:
   pip install nuscenes-devkit pyquaternion

4. Folder structure should be:
   ~/Desktop/nuscenes/
   ├── samples/
   │   └── CAM_FRONT/
   ├── sweeps/
   ├── maps/
   └── v1.0-mini/
       ├── sample.json
       ├── sample_annotation.json
       └── ...

5. Run again:
   python cross_dataset_eval.py
""")
        return
    
    if not NUSCENES_AVAILABLE:
        print("Please install nuscenes-devkit:")
        print("  pip install nuscenes-devkit pyquaternion")
        return
    
    # Run evaluation
    results = evaluate_cross_dataset(MODEL_PATH, NUSCENES_PATH)
    
    if results:
        # Create plots
        os.makedirs('plots_and_graphs', exist_ok=True)
        create_comparison_plot(results, 'plots_and_graphs/cross_dataset_nuscenes.png')
        
        # Open plot
        import subprocess
        subprocess.run(['open', 'plots_and_graphs/cross_dataset_nuscenes.png'], check=False)


if __name__ == "__main__":
    main()
