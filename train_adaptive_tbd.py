"""
================================================================================
ADAPTIVE TBD-NET: Camera-Agnostic Temporal Depth Estimation
================================================================================
Inspired by: GenDepth, FoVA-Depth, UniDepth, MiDaS

Key innovations:
1. Angular features (camera-independent)
2. Camera parameters as conditioning input
3. Vehicle height as learnable/input parameter
4. Scale-invariant + ordinal loss
5. Camera augmentation during training
================================================================================
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import time
from datetime import timedelta
import random

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"{'='*70}")
print("ADAPTIVE TBD-NET: Camera-Agnostic Depth Estimation")
print(f"{'='*70}")
print(f"Device: {device}")

sys.path.insert(0, 'src')
from kitti_loader import KITTITrackingLoader

# ==============================================================================
# CONFIG
# ==============================================================================
MAX_EPOCHS = 150
BATCH_SIZE = 128
SEQ_LENGTH = 10
STRIDE = 1
SEED = 42
LEARNING_RATE = 3e-4

KITTI_PATH = os.path.expanduser("~/Desktop/KITTI")

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# ==============================================================================
# CAMERA-AGNOSTIC FEATURE EXTRACTION
# ==============================================================================
class CameraAgnosticFeatures:
    """
    Extracts camera-independent features from bounding boxes.
    
    Instead of pixel-based features (which depend on resolution/focal length),
    we use:
    1. Angular size (radians) - camera independent
    2. Normalized positions (0-1 range)
    3. Aspect ratios (dimensionless)
    4. Explicit camera parameters as separate inputs
    """
    
    @staticmethod
    def bbox_to_angular(bbox, focal_length, img_width, img_height):
        """
        Convert bbox to angular features.
        
        Angular size: theta = 2 * arctan(pixels / (2 * focal))
        This is independent of resolution!
        """
        x1, y1, x2, y2 = bbox
        
        # Pixel measurements
        h_px = max(y2 - y1, 1)
        w_px = max(x2 - x1, 1)
        cx_px = (x1 + x2) / 2
        cy_px = (y1 + y2) / 2
        
        # Angular sizes (in radians) - CAMERA INDEPENDENT
        theta_h = 2 * np.arctan(h_px / (2 * focal_length))  # Vertical angular size
        theta_w = 2 * np.arctan(w_px / (2 * focal_length))  # Horizontal angular size
        
        # Normalized positions (0-1) - RESOLUTION INDEPENDENT
        cx_norm = cx_px / img_width
        cy_norm = cy_px / img_height
        
        # Dimensionless ratios - ALWAYS INDEPENDENT
        aspect_ratio = w_px / h_px
        area_ratio = (h_px * w_px) / (img_width * img_height)
        
        return {
            'theta_h': theta_h,           # Angular height (rad)
            'theta_w': theta_w,           # Angular width (rad)
            'cx_norm': cx_norm,           # Normalized center x (0-1)
            'cy_norm': cy_norm,           # Normalized center y (0-1)
            'aspect': aspect_ratio,       # Width/Height ratio
            'area_norm': area_ratio,      # Normalized area
        }
    
    @staticmethod
    def compute_pinhole_from_angular(theta_h, H_real):
        """
        Compute depth from angular size - no focal length needed!
        
        z = H_real / (2 * tan(theta_h / 2))
        
        This is mathematically equivalent to z = f * H / h, but uses
        angular measurements instead of pixels.
        """
        return H_real / (2 * np.tan(theta_h / 2 + 1e-8))


# ==============================================================================
# CAMERA AUGMENTATION
# ==============================================================================
class CameraAugmentation:
    """
    Simulates different cameras by perturbing focal length and resolution.
    This teaches the model to be robust to camera variations.
    """
    
    def __init__(self, 
                 focal_range=(0.7, 1.3),      # ±30% focal length variation
                 resolution_range=(0.5, 1.5), # ±50% resolution variation
                 height_range=(0.9, 1.1),     # ±10% vehicle height uncertainty
                 p=0.5):
        self.focal_range = focal_range
        self.resolution_range = resolution_range
        self.height_range = height_range
        self.p = p
    
    def __call__(self, features, camera_params, vehicle_height):
        """
        Augment by simulating a different camera setup.
        """
        if random.random() > self.p:
            return features, camera_params, vehicle_height
        
        # Simulate different focal length
        focal_scale = random.uniform(*self.focal_range)
        
        # Simulate different resolution
        res_scale = random.uniform(*self.resolution_range)
        
        # Simulate uncertainty in vehicle height
        height_scale = random.uniform(*self.height_range)
        
        # Adjust camera params
        new_camera_params = camera_params.copy()
        new_camera_params[0] *= focal_scale  # focal_length
        new_camera_params[1] *= res_scale    # img_width
        new_camera_params[2] *= res_scale    # img_height
        
        # Adjust vehicle height
        new_vehicle_height = vehicle_height * height_scale
        
        # Note: Angular features don't need adjustment because they're
        # computed from the SAME physical scene - the augmentation
        # simulates measuring the same scene with a different camera
        
        return features, new_camera_params, new_vehicle_height


# ==============================================================================
# ADAPTIVE DATASET
# ==============================================================================
class AdaptiveKITTIDataset(Dataset):
    """
    Dataset that provides camera-agnostic features.
    """
    
    def __init__(self, kitti_path, sequence_ids, seq_length=10, stride=1,
                 augmentation=None, balance=True):
        self.seq_length = seq_length
        self.samples = []
        self.augmentation = augmentation
        
        # Default vehicle heights (can be overridden)
        self.vehicle_heights = {'Car': 1.52, 'Van': 2.00, 'Truck': 2.50}
        
        distance_bins = {'close': [], 'medium': [], 'far': []}
        
        print(f"  Loading {len(sequence_ids)} sequences...")
        
        for seq_id in sequence_ids:
            try:
                loader = KITTITrackingLoader(kitti_path, sequence_id=seq_id)
                focal = loader.get_focal_length()
                img_width, img_height = 1242, 375  # KITTI default
                
                track_data = {}
                for frame_idx in range(len(loader)):
                    for obj in loader.get_ground_truth(frame_idx):
                        if obj['type'] not in ['Car', 'Van', 'Truck']:
                            continue
                        tid = obj['track_id']
                        if tid not in track_data:
                            track_data[tid] = []
                        
                        track_data[tid].append({
                            'frame': frame_idx,
                            'bbox': obj['bbox'],
                            'depth': obj['depth'],
                            'type': obj['type'],
                            'focal': focal,
                            'img_width': img_width,
                            'img_height': img_height,
                        })
                
                seq_samples = 0
                for tid, frames in track_data.items():
                    if len(frames) < seq_length:
                        continue
                    
                    frames = sorted(frames, key=lambda x: x['frame'])
                    
                    for start in range(0, len(frames) - seq_length + 1, stride):
                        seq = frames[start:start + seq_length]
                        
                        # Check continuity
                        frame_nums = [f['frame'] for f in seq]
                        if len(frame_nums) > 1 and max(np.diff(frame_nums)) > 2:
                            continue
                        
                        # Extract camera-agnostic features
                        angular_features = []
                        depths = []
                        
                        for f in seq:
                            feat = CameraAgnosticFeatures.bbox_to_angular(
                                f['bbox'], f['focal'], f['img_width'], f['img_height']
                            )
                            angular_features.append([
                                feat['theta_h'],      # Angular height
                                feat['theta_w'],      # Angular width
                                feat['cx_norm'],      # Normalized x
                                feat['cy_norm'],      # Normalized y
                                feat['aspect'],       # Aspect ratio
                                feat['area_norm'],    # Normalized area
                            ])
                            depths.append(f['depth'])
                        
                        angular_features = np.array(angular_features, dtype=np.float32)
                        depths = np.array(depths, dtype=np.float32)
                        
                        # Temporal derivatives (also camera-agnostic)
                        derivs = np.zeros_like(angular_features)
                        derivs[1:] = angular_features[1:] - angular_features[:-1]
                        
                        full_features = np.concatenate([angular_features, derivs], axis=1)
                        
                        # Velocities
                        velocities = np.zeros(seq_length, dtype=np.float32)
                        velocities[1:] = (depths[1:] - depths[:-1]) / 0.1
                        
                        # Camera parameters (can vary per sequence)
                        camera_params = np.array([
                            focal / 1000.0,           # Normalized focal (~0.7)
                            img_width / 1000.0,       # Normalized width (~1.2)
                            img_height / 1000.0,      # Normalized height (~0.4)
                        ], dtype=np.float32)
                        
                        # Vehicle height
                        vehicle_height = self.vehicle_heights.get(seq[0]['type'], 1.52)
                        
                        sample = {
                            'features': full_features,        # [10, 12] camera-agnostic
                            'depths': depths,                 # [10] ground truth
                            'velocities': velocities,         # [10] ground truth
                            'camera_params': camera_params,   # [3] camera info
                            'vehicle_height': vehicle_height, # scalar
                            'mean_depth': depths.mean()
                        }
                        
                        # Bin by distance
                        mean_d = depths.mean()
                        if mean_d < 10:
                            distance_bins['close'].append(sample)
                        elif mean_d < 30:
                            distance_bins['medium'].append(sample)
                        else:
                            distance_bins['far'].append(sample)
                        seq_samples += 1
                
                print(f"    Seq {seq_id:02d}: {len(track_data):3d} tracks, {seq_samples:5d} samples")
                
            except Exception as e:
                print(f"    Seq {seq_id:02d}: Failed - {e}")
        
        # Balance dataset
        if balance:
            target = max(len(distance_bins['medium']), len(distance_bins['far']))
            if len(distance_bins['close']) > 0 and len(distance_bins['close']) < target:
                factor = min(4, target // len(distance_bins['close']) + 1)
                distance_bins['close'] = distance_bins['close'] * factor
        
        self.samples = distance_bins['close'] + distance_bins['medium'] + distance_bins['far']
        random.shuffle(self.samples)
        print(f"  Total: {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        s = self.samples[idx]
        
        features = s['features'].copy()
        depths = s['depths'].copy()
        velocities = s['velocities'].copy()
        camera_params = s['camera_params'].copy()
        vehicle_height = s['vehicle_height']
        
        # Apply camera augmentation
        if self.augmentation:
            features, camera_params, vehicle_height = self.augmentation(
                features, camera_params, vehicle_height
            )
        
        return {
            'features': torch.FloatTensor(features),
            'depths': torch.FloatTensor(depths),
            'velocities': torch.FloatTensor(velocities),
            'camera_params': torch.FloatTensor(camera_params),
            'vehicle_height': torch.FloatTensor([vehicle_height]),
        }


# ==============================================================================
# ADAPTIVE TBD-NET MODEL
# ==============================================================================
class AdaptiveTBDNet(nn.Module):
    """
    Camera-Agnostic Temporal Bounding-box Depth Network.
    
    Key differences from original:
    1. Takes camera parameters as conditioning input
    2. Takes vehicle height as input (not hardcoded)
    3. Uses angular features (camera-independent)
    4. Predicts depth directly from angular size (no pinhole prior)
    """
    
    def __init__(self, feature_dim=12, hidden=128, camera_dim=3):
        super().__init__()
        
        # Camera parameter encoder
        self.camera_encoder = nn.Sequential(
            nn.Linear(camera_dim + 1, 32),  # +1 for vehicle height
            nn.ReLU(),
            nn.Linear(32, 32),
        )
        
        # Feature encoder (camera-agnostic features)
        self.feature_encoder = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
        )
        
        # FiLM conditioning: modulate features based on camera
        self.film_gamma = nn.Linear(32, 64)
        self.film_beta = nn.Linear(32, 64)
        
        # Temporal convolutions
        self.conv1 = nn.Conv1d(64, hidden, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.conv3 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.bn3 = nn.BatchNorm1d(hidden)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.15)
        
        # Output heads
        self.depth_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
            nn.Softplus()  # Ensure positive depth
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
            nn.Softplus()
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)
    
    def forward(self, features, camera_params, vehicle_height):
        """
        Args:
            features: [B, T, 12] - camera-agnostic angular features
            camera_params: [B, 3] - [focal, width, height] normalized
            vehicle_height: [B, 1] - assumed vehicle height in meters
        
        Returns:
            depths: [B, T] - predicted depths
            velocities: [B, T] - predicted velocities
            uncertainty: [B, T] - prediction uncertainty
        """
        B, T, _ = features.shape
        
        # Encode camera parameters
        camera_input = torch.cat([camera_params, vehicle_height], dim=1)  # [B, 4]
        camera_embed = self.camera_encoder(camera_input)  # [B, 32]
        
        # FiLM parameters
        gamma = self.film_gamma(camera_embed).unsqueeze(1)  # [B, 1, 64]
        beta = self.film_beta(camera_embed).unsqueeze(1)    # [B, 1, 64]
        
        # Encode features
        h = self.feature_encoder(features)  # [B, T, 64]
        
        # Apply FiLM conditioning
        h = gamma * h + beta  # [B, T, 64]
        
        # Temporal convolutions
        h = h.transpose(1, 2)  # [B, 64, T]
        h1 = self.dropout(self.relu(self.bn1(self.conv1(h))))
        h2 = self.dropout(self.relu(self.bn2(self.conv2(h1)))) + h1
        h3 = self.relu(self.bn3(self.conv3(h2))) + h2
        h = h3.transpose(1, 2)  # [B, T, hidden]
        
        # Compute physics-based prior from angular size
        theta_h = features[:, :, 0]  # Angular height [B, T]
        z_prior = vehicle_height / (2 * torch.tan(theta_h / 2 + 1e-8))  # [B, T]
        
        # Predict refinement
        depth_raw = self.depth_head(h).squeeze(-1)  # [B, T]
        
        # Final depth: prior + learned correction (bounded)
        depths = z_prior + torch.tanh(depth_raw - z_prior.mean()) * 20
        depths = torch.clamp(depths, min=1.0, max=150.0)
        
        # Velocity and uncertainty
        velocities = self.velocity_head(h).squeeze(-1) * 30  # Scale to reasonable range
        uncertainty = self.uncertainty_head(h).squeeze(-1) + 0.1
        
        return depths, velocities, uncertainty


# ==============================================================================
# SCALE-INVARIANT LOSS
# ==============================================================================
class ScaleInvariantLoss(nn.Module):
    """
    Scale-invariant loss inspired by MiDaS.
    
    L = mean((log(pred) - log(gt))^2) - λ * mean(log(pred) - log(gt))^2
    
    This is robust to global scale differences between datasets.
    """
    
    def __init__(self, lambd=0.5, ord_weight=0.1):
        super().__init__()
        self.lambd = lambd
        self.ord_weight = ord_weight
        self.smooth_l1 = nn.SmoothL1Loss(reduction='none')
    
    def forward(self, pred, gt, uncertainty=None):
        # Clamp to avoid log(0)
        pred = torch.clamp(pred, min=0.1)
        gt = torch.clamp(gt, min=0.1)
        
        # Scale-invariant log loss
        diff = torch.log(pred) - torch.log(gt)
        si_loss = torch.mean(diff ** 2) - self.lambd * (torch.mean(diff) ** 2)
        
        # Ordinal loss: preserve relative ordering
        # Compare pairs of points: if gt[i] < gt[j], pred[i] should be < pred[j]
        ord_loss = self._ordinal_loss(pred, gt)
        
        # Standard L1 for fine-grained accuracy
        l1_loss = self.smooth_l1(pred, gt).mean()
        
        # Uncertainty weighting (if provided)
        if uncertainty is not None:
            weights = 1.0 / (uncertainty ** 2 + 1e-6)
            weighted_l1 = (self.smooth_l1(pred, gt) * weights).mean()
            reg = torch.log(uncertainty + 1e-6).mean()
            l1_loss = weighted_l1 + 0.5 * reg
        
        return si_loss + l1_loss + self.ord_weight * ord_loss
    
    def _ordinal_loss(self, pred, gt):
        """Penalize incorrect ordering of depth predictions."""
        B, T = pred.shape
        if T < 2:
            return torch.tensor(0.0, device=pred.device)
        
        # Compare adjacent frames
        pred_diff = pred[:, 1:] - pred[:, :-1]
        gt_diff = gt[:, 1:] - gt[:, :-1]
        
        # Penalize when signs disagree
        sign_agree = torch.sign(pred_diff) * torch.sign(gt_diff)
        ord_loss = torch.clamp(-sign_agree, min=0).mean()
        
        return ord_loss


class AdaptiveLoss(nn.Module):
    """Combined loss for adaptive TBD-Net."""
    
    def __init__(self):
        super().__init__()
        self.si_loss = ScaleInvariantLoss()
        self.smooth_l1 = nn.SmoothL1Loss(reduction='none')
    
    def forward(self, pred_d, pred_v, unc, gt_d, gt_v):
        # Depth loss (scale-invariant)
        depth_loss = self.si_loss(pred_d, gt_d, unc)
        
        # Velocity loss
        vel_loss = self.smooth_l1(pred_v[:, 1:], gt_v[:, 1:]).mean()
        
        # Smoothness loss
        smooth = ((pred_d[:, 1:] - pred_d[:, :-1]) ** 2).mean()
        
        # Physics consistency
        pred_vel_from_depth = (pred_d[:, 1:] - pred_d[:, :-1]) / 0.1
        physics = self.smooth_l1(pred_v[:, 1:], pred_vel_from_depth).mean()
        
        total = depth_loss + 0.3 * vel_loss + 0.05 * smooth + 0.1 * physics
        
        return {
            'total': total,
            'depth': depth_loss,
            'velocity': vel_loss,
            'smooth': smooth,
            'physics': physics
        }


# ==============================================================================
# TRAINING
# ==============================================================================
def train_adaptive_model():
    print(f"\n{'='*70}")
    print("PHASE 1: TRAINING ADAPTIVE TBD-NET")
    print(f"{'='*70}")
    
    train_seqs = list(range(0, 15))
    val_seqs = list(range(15, 18))
    test_seqs = [18, 19, 20]
    
    print(f"\nTrain: {train_seqs}")
    print(f"Val:   {val_seqs}")
    print(f"Test:  {test_seqs}")
    
    # Data with camera augmentation
    print("\nLoading training data...")
    cam_aug = CameraAugmentation(
        focal_range=(0.7, 1.3),
        resolution_range=(0.6, 1.4),
        height_range=(0.85, 1.15),
        p=0.5
    )
    
    train_data = AdaptiveKITTIDataset(KITTI_PATH, train_seqs, SEQ_LENGTH, STRIDE, 
                                       augmentation=cam_aug, balance=True)
    val_data = AdaptiveKITTIDataset(KITTI_PATH, val_seqs, SEQ_LENGTH, 2, 
                                     augmentation=None, balance=False)
    test_data = AdaptiveKITTIDataset(KITTI_PATH, test_seqs, SEQ_LENGTH, 2,
                                      augmentation=None, balance=False)
    
    train_loader = DataLoader(train_data, BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_data, BATCH_SIZE, shuffle=False)
    
    print(f"\nTrain: {len(train_data):,} samples")
    print(f"Val:   {len(val_data):,} samples")
    print(f"Test:  {len(test_data):,} samples")
    
    # Model
    model = AdaptiveTBDNet(feature_dim=12, hidden=128, camera_dim=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nAdaptive TBD-Net Parameters: {n_params:,}")
    
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    criterion = AdaptiveLoss()
    
    train_losses, val_losses, val_maes = [], [], []
    best_val_loss = float('inf')
    start_time = time.time()
    
    print(f"\n{'='*70}")
    print(f"TRAINING ({MAX_EPOCHS} epochs, NO early stopping)")
    print(f"{'='*70}\n")
    
    for epoch in range(1, MAX_EPOCHS + 1):
        # Train
        model.train()
        train_loss = 0
        for batch in train_loader:
            feat = batch['features'].to(device)
            gt_d = batch['depths'].to(device)
            gt_v = batch['velocities'].to(device)
            cam = batch['camera_params'].to(device)
            vh = batch['vehicle_height'].to(device)
            
            optimizer.zero_grad()
            pred_d, pred_v, unc = model(feat, cam, vh)
            losses = criterion(pred_d, pred_v, unc, gt_d, gt_v)
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += losses['total'].item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validate
        model.eval()
        val_loss, val_mae = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                feat = batch['features'].to(device)
                gt_d = batch['depths'].to(device)
                gt_v = batch['velocities'].to(device)
                cam = batch['camera_params'].to(device)
                vh = batch['vehicle_height'].to(device)
                
                pred_d, pred_v, unc = model(feat, cam, vh)
                losses = criterion(pred_d, pred_v, unc, gt_d, gt_v)
                val_loss += losses['total'].item()
                val_mae += torch.abs(pred_d - gt_d).mean().item()
        
        val_loss /= len(val_loader)
        val_mae /= len(val_loader)
        val_losses.append(val_loss)
        val_maes.append(val_mae)
        scheduler.step()
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'outputs/adaptive_tbd_net.pth')
            marker = "✓ Best!"
        else:
            marker = ""
        
        if epoch <= 5 or epoch % 10 == 0 or epoch == MAX_EPOCHS:
            print(f"Epoch {epoch:3d}/{MAX_EPOCHS} | Train: {train_loss:.4f} | "
                  f"Val: {val_loss:.4f} | MAE: {val_mae:.2f}m | "
                  f"LR: {scheduler.get_last_lr()[0]:.6f} {marker}")
    
    total_time = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"Training Complete! Time: {timedelta(seconds=int(total_time))}")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"{'='*70}")
    
    # Load best model
    model.load_state_dict(torch.load('outputs/adaptive_tbd_net.pth', weights_only=True))
    
    return model, train_losses, val_losses, val_maes, test_loader


# ==============================================================================
# TESTING
# ==============================================================================
def test_model(model, test_loader):
    print(f"\n{'='*70}")
    print("PHASE 2: TESTING ON HELD-OUT SEQUENCES")
    print(f"{'='*70}")
    
    model.eval()
    
    all_gt = []
    all_pred = []
    all_pinhole = []
    distances = []
    
    with torch.no_grad():
        for batch in test_loader:
            feat = batch['features'].to(device)
            gt_d = batch['depths'].to(device)
            cam = batch['camera_params'].to(device)
            vh = batch['vehicle_height'].to(device)
            
            pred_d, _, _ = model(feat, cam, vh)
            
            # Compute pinhole baseline from angular features
            theta_h = feat[:, :, 0]  # Angular height
            z_pin = vh / (2 * torch.tan(theta_h / 2 + 1e-8))
            
            all_gt.extend(gt_d.cpu().numpy().flatten())
            all_pred.extend(pred_d.cpu().numpy().flatten())
            all_pinhole.extend(z_pin.cpu().numpy().flatten())
            
            # Track distances
            mean_d = gt_d.mean(dim=1).cpu().numpy()
            for md in mean_d:
                if md < 10:
                    distances.extend(['close'] * 10)
                elif md < 30:
                    distances.extend(['medium'] * 10)
                else:
                    distances.extend(['far'] * 10)
    
    all_gt = np.array(all_gt)
    all_pred = np.array(all_pred)
    all_pinhole = np.array(all_pinhole)
    distances = np.array(distances)
    
    # Metrics
    pred_mae = np.abs(all_pred - all_gt).mean()
    pin_mae = np.abs(all_pinhole - all_gt).mean()
    improvement = (pin_mae - pred_mae) / pin_mae * 100
    
    print(f"\nResults on {len(all_gt)} test points:")
    print(f"  Pinhole MAE:        {pin_mae:.2f}m")
    print(f"  Adaptive TBD-Net:   {pred_mae:.2f}m")
    print(f"  Improvement:        {improvement:.1f}%")
    
    print(f"\nBy distance:")
    for dist in ['close', 'medium', 'far']:
        mask = distances == dist
        if mask.sum() > 0:
            pin_m = np.abs(all_pinhole[mask] - all_gt[mask]).mean()
            pred_m = np.abs(all_pred[mask] - all_gt[mask]).mean()
            print(f"  {dist.upper():8s}: Pinhole={pin_m:.2f}m, Adaptive={pred_m:.2f}m, n={mask.sum()}")
    
    return {
        'gt': all_gt,
        'pred': all_pred,
        'pinhole': all_pinhole,
        'distances': distances
    }


# ==============================================================================
# VISUALIZATION
# ==============================================================================
def create_plots(train_losses, val_losses, val_maes, results):
    print(f"\n{'='*70}")
    print("PHASE 3: CREATING VISUALIZATIONS")
    print(f"{'='*70}")
    
    os.makedirs('plots_and_graphs', exist_ok=True)
    
    all_gt = results['gt']
    all_pred = results['pred']
    all_pinhole = results['pinhole']
    distances = results['distances']
    
    pred_errors = np.abs(all_pred - all_gt)
    pin_errors = np.abs(all_pinhole - all_gt)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'Adaptive TBD-Net Results ({len(all_gt)} Test Points)', 
                 fontsize=14, fontweight='bold')
    
    colors = {'close': '#3498db', 'medium': '#e67e22', 'far': '#2ecc71'}
    
    # (0,0) Pinhole scatter
    ax = axes[0, 0]
    for dist in ['close', 'medium', 'far']:
        mask = distances == dist
        ax.scatter(all_gt[mask], all_pinhole[mask], c=colors[dist], s=10, alpha=0.5, label=dist.capitalize())
    lim = max(all_gt.max(), all_pred.max()) * 1.1
    ax.plot([0, lim], [0, lim], 'k--', lw=1.5, alpha=0.7)
    ax.set_xlabel('True Depth [m]')
    ax.set_ylabel('Predicted Depth [m]')
    ax.set_title(f'Pinhole Baseline (MAE: {pin_errors.mean():.2f}m)')
    ax.legend()
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.grid(True, alpha=0.3)
    
    # (0,1) Adaptive TBD-Net scatter
    ax = axes[0, 1]
    for dist in ['close', 'medium', 'far']:
        mask = distances == dist
        ax.scatter(all_gt[mask], all_pred[mask], c=colors[dist], s=10, alpha=0.5, label=dist.capitalize())
    ax.plot([0, lim], [0, lim], 'k--', lw=1.5, alpha=0.7)
    ax.set_xlabel('True Depth [m]')
    ax.set_ylabel('Predicted Depth [m]')
    ax.set_title(f'Adaptive TBD-Net (MAE: {pred_errors.mean():.2f}m)')
    ax.legend()
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.grid(True, alpha=0.3)
    
    # (0,2) Error by distance
    ax = axes[0, 2]
    dists = ['Close', 'Medium', 'Far']
    pin_maes = [np.abs(all_pinhole[distances == d.lower()] - all_gt[distances == d.lower()]).mean() 
                for d in dists]
    pred_maes = [np.abs(all_pred[distances == d.lower()] - all_gt[distances == d.lower()]).mean() 
                 for d in dists]
    
    x = np.arange(3)
    width = 0.35
    ax.bar(x - width/2, pin_maes, width, color='gray', label='Pinhole')
    ax.bar(x + width/2, pred_maes, width, color='#3498db', label='Adaptive TBD-Net')
    ax.set_xticks(x)
    ax.set_xticklabels(dists)
    ax.set_ylabel('Depth MAE [m]')
    ax.set_title('Error by Distance')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # (1,0) Training curves
    ax = axes[1, 0]
    ax.plot(train_losses, 'b-', label='Train', alpha=0.8)
    ax.plot(val_losses, 'r-', label='Val', alpha=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Curves')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # (1,1) Error histogram
    ax = axes[1, 1]
    ax.hist(pin_errors, bins=50, alpha=0.6, color='gray', 
            label=f'Pinhole (MAE: {pin_errors.mean():.2f}m)', edgecolor='black')
    ax.hist(pred_errors, bins=50, alpha=0.6, color='#3498db', 
            label=f'Adaptive (MAE: {pred_errors.mean():.2f}m)', edgecolor='black')
    ax.set_xlabel('Absolute Error [m]')
    ax.set_ylabel('Count')
    ax.set_title('Error Distribution')
    ax.legend()
    ax.set_xlim(0, 20)
    ax.grid(True, alpha=0.3)
    
    # (1,2) Summary
    ax = axes[1, 2]
    ax.axis('off')
    
    improvement = (pin_errors.mean() - pred_errors.mean()) / pin_errors.mean() * 100
    
    summary = f"""
    ADAPTIVE TBD-NET SUMMARY
    {'═'*40}
    
    Camera-Agnostic Features:
      • Angular size (radians)
      • Normalized positions
      • Aspect ratios
    
    Camera Conditioning:
      • Focal length as input
      • Image dimensions as input
      • Vehicle height as input
    
    Training Augmentation:
      • Focal length: ±30%
      • Resolution: ±40%
      • Vehicle height: ±15%
    
    Results:
      Pinhole MAE:  {pin_errors.mean():.2f}m
      Adaptive MAE: {pred_errors.mean():.2f}m
      Improvement:  {improvement:.1f}%
    
    {'═'*40}
    """
    
    ax.text(0.05, 0.95, summary, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#f0f0f0', edgecolor='gray'))
    
    plt.tight_layout()
    plt.savefig('plots_and_graphs/adaptive_tbd_results.png', dpi=150, 
                bbox_inches='tight', facecolor='white')
    plt.close()
    
    print("✓ Saved: plots_and_graphs/adaptive_tbd_results.png")
    
    # Open plot
    import subprocess
    subprocess.run(['open', 'plots_and_graphs/adaptive_tbd_results.png'], check=False)


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    # Train
    model, train_losses, val_losses, val_maes, test_loader = train_adaptive_model()
    
    # Test
    results = test_model(model, test_loader)
    
    # Visualize
    create_plots(train_losses, val_losses, val_maes, results)
    
    print(f"\n{'='*70}")
    print("ADAPTIVE TBD-NET COMPLETE!")
    print(f"{'='*70}")
    print("\nKey features:")
    print("  ✓ Camera-agnostic angular features")
    print("  ✓ Camera parameters as input (focal, resolution)")
    print("  ✓ Vehicle height as input (not hardcoded)")
    print("  ✓ Scale-invariant loss")
    print("  ✓ Camera augmentation during training")
    print("\nThis model should generalize better to new cameras and environments!")


if __name__ == "__main__":
    main()
