import os
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

sys.path.insert(0, 'src')
from kitti_loader import KITTITrackingLoader

KITTI_PATH = os.path.expanduser("~/Desktop/KITTI")
NUSCENES_PATH = os.path.expanduser("~/Desktop/nuscenes")
MODEL_PATH = "outputs/adaptive_tbd_v2.pth"


class AdaptiveTBDNet(nn.Module):
    def __init__(self, input_dim=14, hidden=128, camera_dim=4):
        super().__init__()
        self.camera_encoder = nn.Sequential(
            nn.Linear(camera_dim, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
        )
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(),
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
            nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1),
        )
        self.velocity_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1),
        )
        self.uncertainty_head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1), nn.Softplus(),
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
        depth_corr = self.depth_head(h).squeeze(-1)
        depth_corr = torch.tanh(depth_corr) * 15
        depths = pinhole_depths + depth_corr
        depths = torch.clamp(depths, min=1.0, max=150.0)
        return depths


def load_kitti_data():
    print("Loading KITTI test data...")
    
    model = AdaptiveTBDNet().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True, map_location=device))
    model.eval()
    
    TEST_SEQS = [18, 19, 20]
    VEHICLE_HEIGHTS = {'Car': 1.52, 'Van': 2.00, 'Truck': 2.50}
    
    all_gt, all_pred = [], []
    
    for seq_id in TEST_SEQS:
        loader = KITTITrackingLoader(KITTI_PATH, sequence_id=seq_id)
        focal = loader.get_focal_length()
        img_w, img_h = 1242, 375
        
        track_data = {}
        for frame_idx in range(len(loader)):
            for obj in loader.get_ground_truth(frame_idx):
                if obj['type'] not in ['Car', 'Van', 'Truck']:
                    continue
                tid = obj['track_id']
                if tid not in track_data:
                    track_data[tid] = []
                track_data[tid].append({
                    'frame': frame_idx, 'bbox': obj['bbox'],
                    'depth': obj['depth'], 'type': obj['type'], 'focal': focal,
                })
        
        for tid, frames in track_data.items():
            if len(frames) < 10:
                continue
            frames = sorted(frames, key=lambda x: x['frame'])
            
            for start in range(0, len(frames) - 10 + 1, 5):
                seq = frames[start:start + 10]
                H_real = VEHICLE_HEIGHTS.get(seq[0]['type'], 1.52)
                
                features, gt_depths, pinhole_depths = [], [], []
                for f in seq:
                    x1, y1, x2, y2 = f['bbox']
                    h = max(y2 - y1, 1)
                    w = max(x2 - x1, 1)
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    z_pin = (f['focal'] * H_real) / h
                    features.append([h/img_h, w/img_w, cx/img_w, cy/img_h, w/h, (h*w)/(img_h*img_w), z_pin/100])
                    gt_depths.append(f['depth'])
                    pinhole_depths.append(z_pin)
                
                features = np.array(features, dtype=np.float32)
                derivs = np.zeros_like(features)
                derivs[1:] = features[1:] - features[:-1]
                full_features = np.concatenate([features, derivs], axis=1)
                
                camera_params = np.array([focal/1000, img_w/1000, img_h/1000, H_real], dtype=np.float32)
                
                with torch.no_grad():
                    pred = model(
                        torch.FloatTensor(full_features).unsqueeze(0).to(device),
                        torch.FloatTensor(pinhole_depths).unsqueeze(0).to(device),
                        torch.FloatTensor(camera_params).unsqueeze(0).to(device)
                    )
                
                all_gt.extend(gt_depths)
                all_pred.extend(pred.squeeze().cpu().numpy())
    
    print(f"  Loaded {len(all_gt)} samples")
    return np.array(all_gt), np.array(all_pred)


def load_nuscenes_data():
    print("Loading nuScenes test data...")
    
    try:
        from nuscenes.nuscenes import NuScenes
        from nuscenes.utils.data_classes import Box
        from pyquaternion import Quaternion
    except ImportError:
        print("nuScenes not available")
        return None, None
    
    model = AdaptiveTBDNet().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True, map_location=device))
    model.eval()
    
    nusc = NuScenes(version='v1.0-mini', dataroot=NUSCENES_PATH, verbose=False)
    
    VEHICLE_CATEGORIES = ['vehicle.car', 'vehicle.truck', 'vehicle.bus.bendy',
                          'vehicle.bus.rigid', 'vehicle.construction', 'vehicle.trailer']
    ASSUMED_HEIGHT = 1.52
    
    all_gt, all_pred = [], []
    
    for scene in nusc.scene:
        sample_token = scene['first_sample_token']
        track_data = {}
        frame_idx = 0
        
        while sample_token:
            sample = nusc.get('sample', sample_token)
            cam_token = sample['data']['CAM_FRONT']
            cam_data = nusc.get('sample_data', cam_token)
            
            cs_record = nusc.get('calibrated_sensor', cam_data['calibrated_sensor_token'])
            intrinsic = np.array(cs_record['camera_intrinsic'])
            focal = intrinsic[0, 0]
            img_w, img_h = 1600, 900
            
            ego_pose = nusc.get('ego_pose', cam_data['ego_pose_token'])
            
            for ann_token in sample['anns']:
                ann = nusc.get('sample_annotation', ann_token)
                if ann['category_name'] not in VEHICLE_CATEGORIES:
                    continue
                
                box = Box(ann['translation'], ann['size'], Quaternion(ann['rotation']))
                box.translate(-np.array(ego_pose['translation']))
                box.rotate(Quaternion(ego_pose['rotation']).inverse)
                box.translate(-np.array(cs_record['translation']))
                box.rotate(Quaternion(cs_record['rotation']).inverse)
                
                if box.center[2] <= 1 or box.center[2] > 80:
                    continue
                
                corners = box.corners()
                pts_2d = intrinsic @ corners
                pts_2d = pts_2d[:2] / pts_2d[2:3]
                
                x1, y1 = np.min(pts_2d[0]), np.min(pts_2d[1])
                x2, y2 = np.max(pts_2d[0]), np.max(pts_2d[1])
                
                if x2 < 0 or x1 > img_w or y2 < 0 or y1 > img_h:
                    continue
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img_w, x2), min(img_h, y2)
                
                if (y2 - y1) < 25 or (x2 - x1) < 25:
                    continue
                
                instance_token = ann['instance_token']
                if instance_token not in track_data:
                    track_data[instance_token] = []
                
                track_data[instance_token].append({
                    'frame': frame_idx,
                    'bbox': [x1, y1, x2, y2],
                    'depth': box.center[2],
                    'focal': focal,
                    'img_w': img_w, 'img_h': img_h,
                })
            
            sample_token = sample['next']
            frame_idx += 1
        
        for instance_token, frames in track_data.items():
            if len(frames) < 10:
                continue
            frames = sorted(frames, key=lambda x: x['frame'])
            
            for start in range(0, len(frames) - 10 + 1, 5):
                seq = frames[start:start + 10]
                
                features, gt_depths, pinhole_depths = [], [], []
                for f in seq:
                    x1, y1, x2, y2 = f['bbox']
                    h = max(y2 - y1, 1)
                    w = max(x2 - x1, 1)
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    z_pin = (f['focal'] * ASSUMED_HEIGHT) / h
                    features.append([h/f['img_h'], w/f['img_w'], cx/f['img_w'], cy/f['img_h'], 
                                    w/h, (h*w)/(f['img_h']*f['img_w']), z_pin/100])
                    gt_depths.append(f['depth'])
                    pinhole_depths.append(z_pin)
                
                features = np.array(features, dtype=np.float32)
                derivs = np.zeros_like(features)
                derivs[1:] = features[1:] - features[:-1]
                full_features = np.concatenate([features, derivs], axis=1)
                
                f0 = seq[0]
                camera_params = np.array([f0['focal']/1000, f0['img_w']/1000, f0['img_h']/1000, ASSUMED_HEIGHT], dtype=np.float32)
                
                with torch.no_grad():
                    pred = model(
                        torch.FloatTensor(full_features).unsqueeze(0).to(device),
                        torch.FloatTensor(pinhole_depths).unsqueeze(0).to(device),
                        torch.FloatTensor(camera_params).unsqueeze(0).to(device)
                    )
                
                all_gt.extend(gt_depths)
                all_pred.extend(pred.squeeze().cpu().numpy())
    
    if len(all_gt) == 0:
        return None, None
    print(f"  Loaded {len(all_gt)} samples")
    return np.array(all_gt), np.array(all_pred)


def create_final_plot(kitti_gt, kitti_pred, nusc_gt, nusc_pred, save_path):
    kitti_err = np.abs(kitti_pred - kitti_gt)
    kitti_mae = kitti_err.mean()
    
    nusc_err = np.abs(nusc_pred - nusc_gt)
    nusc_mae = nusc_err.mean()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle("Project Model: Depth Estimation Results", fontsize=18, fontweight='bold', y=0.98)
    
    ax = axes[0, 0]
    ax.scatter(kitti_gt, kitti_pred, c='#3498db', s=10, alpha=0.4)
    lim = max(kitti_gt.max(), kitti_pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k--', lw=2, label='Perfect Prediction')
    ax.set_xlabel('Ground Truth Depth [m]', fontsize=12)
    ax.set_ylabel('Predicted Depth [m]', fontsize=12)
    ax.set_title(f'KITTI Dataset\nMAE = {kitti_mae:.2f} m  |  n = {len(kitti_gt):,}', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.grid(True, alpha=0.3)
    ax.text(0.95, 0.05, 'MAE = Mean Absolute Error', transform=ax.transAxes, 
            fontsize=9, ha='right', style='italic', color='gray')
    
    ax = axes[0, 1]
    ax.scatter(nusc_gt, nusc_pred, c='#e74c3c', s=10, alpha=0.4)
    lim = max(nusc_gt.max(), nusc_pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k--', lw=2, label='Perfect Prediction')
    ax.set_xlabel('Ground Truth Depth [m]', fontsize=12)
    ax.set_ylabel('Predicted Depth [m]', fontsize=12)
    ax.set_title(f'nuScenes Dataset (Cross-Dataset Test)\nMAE = {nusc_mae:.2f} m  |  n = {len(nusc_gt):,}', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.grid(True, alpha=0.3)
    ax.text(0.95, 0.05, 'MAE = Mean Absolute Error', transform=ax.transAxes, 
            fontsize=9, ha='right', style='italic', color='gray')
    
    ax = axes[1, 0]
    bins = np.linspace(0, min(20, np.percentile(kitti_err, 98)), 50)
    ax.hist(kitti_err, bins=bins, color='#3498db', edgecolor='#2980b9', alpha=0.8)
    ax.axvline(kitti_mae, color='red', linestyle='--', linewidth=2.5, label=f'MAE = {kitti_mae:.2f} m')
    ax.axvline(np.median(kitti_err), color='orange', linestyle=':', linewidth=2, label=f'Median = {np.median(kitti_err):.2f} m')
    ax.set_xlabel('Absolute Error [m]', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('KITTI Error Distribution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    bins = np.linspace(0, min(25, np.percentile(nusc_err, 98)), 50)
    ax.hist(nusc_err, bins=bins, color='#e74c3c', edgecolor='#c0392b', alpha=0.8)
    ax.axvline(nusc_mae, color='blue', linestyle='--', linewidth=2.5, label=f'MAE = {nusc_mae:.2f} m')
    ax.axvline(np.median(nusc_err), color='orange', linestyle=':', linewidth=2, label=f'Median = {np.median(nusc_err):.2f} m')
    ax.set_xlabel('Absolute Error [m]', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('nuScenes Error Distribution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"\nSaved: {save_path}")
    return kitti_mae, nusc_mae


def main():
    os.makedirs('plots_and_graphs', exist_ok=True)
    
    print("=" * 60)
    print("Project Model - Final Results")
    print("=" * 60)
    
    kitti_gt, kitti_pred = load_kitti_data()
    nusc_gt, nusc_pred = load_nuscenes_data()
    
    if nusc_gt is None:
        print("ERROR: nuScenes data not available")
        return
    
    kitti_mae, nusc_mae = create_final_plot(kitti_gt, kitti_pred, nusc_gt, nusc_pred, 
                                             'plots_and_graphs/project_results.png')
    
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"KITTI MAE:    {kitti_mae:.2f} m")
    print(f"nuScenes MAE: {nusc_mae:.2f} m")
    print("=" * 60)
    
    import subprocess
    subprocess.run(['open', 'plots_and_graphs/project_results.png'])


if __name__ == "__main__":
    main()
