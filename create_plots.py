"""
================================================================================
VISUALIZATION: MiDaS vs TBD-Net Distance Comparisons
================================================================================
NO RETRAINING - Uses pre-trained models
Creates clean, professional plots
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import cv2
import shutil
import subprocess

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

sys.path.insert(0, 'src')
from kitti_loader import KITTITrackingLoader

# Paths
KITTI_PATH = os.path.expanduser("~/Desktop/KITTI")
KITTI_IMAGE_PATH = os.path.join(KITTI_PATH, "training/image_02")
OUTPUT_DIR = "plots_and_graphs"
MODEL_PATH = "outputs/tbd_net_midas_compare.pth"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Plot style - clean and professional
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'lines.linewidth': 2,
})

# ==============================================================================
# TBD-NET MODEL (same architecture as training)
# ==============================================================================
class TBDNet(nn.Module):
    def __init__(self, input_dim=14, hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(),
        )
        self.conv1 = nn.Conv1d(64, hidden, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.conv3 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.bn3 = nn.BatchNorm1d(hidden)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.15)
        self.depth_head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))
        self.velocity_head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))
        self.uncertainty_head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1), nn.Softplus())
    
    def forward(self, x):
        z_pin = x[:, :, 6] * 50
        h = self.encoder(x)
        h = h.transpose(1, 2)
        h1 = self.dropout(self.relu(self.bn1(self.conv1(h))))
        h2 = self.dropout(self.relu(self.bn2(self.conv2(h1)))) + h1
        h3 = self.relu(self.bn3(self.conv3(h2))) + h2
        h = h3.transpose(1, 2)
        depth_corr = self.depth_head(h).squeeze(-1)
        vel = self.velocity_head(h).squeeze(-1)
        unc = self.uncertainty_head(h).squeeze(-1) + 0.1
        depths = z_pin + torch.tanh(depth_corr) * 15
        velocities = torch.tanh(vel) * 30
        return depths, velocities, unc


# ==============================================================================
# LOAD MODELS
# ==============================================================================
print("\n" + "="*60)
print("LOADING MODELS")
print("="*60)

# Load TBD-Net
print("\nLoading TBD-Net...")
tbd_model = TBDNet(input_dim=14).to(device)
tbd_model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
tbd_model.eval()
print(f"  Loaded from: {MODEL_PATH}")

# Load MiDaS
print("\nLoading MiDaS...")
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
midas.to(device)
midas.eval()
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
transform = midas_transforms.small_transform
print("  MiDaS loaded")


# ==============================================================================
# DATA LOADING FUNCTIONS
# ==============================================================================
def load_test_sequences():
    """Load test data with image paths."""
    test_seqs = [18, 19, 20]
    samples = {'close': [], 'medium': [], 'far': []}
    
    for seq_id in test_seqs:
        loader = KITTITrackingLoader(KITTI_PATH, sequence_id=seq_id)
        focal = loader.get_focal_length()
        img_dir = os.path.join(KITTI_IMAGE_PATH, f'{seq_id:04d}')
        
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
                    'img_path': os.path.join(img_dir, f'{frame_idx:06d}.png'),
                    'seq_id': seq_id,
                    'track_id': tid
                })
        
        for tid, frames in track_data.items():
            if len(frames) < 10:
                continue
            frames = sorted(frames, key=lambda x: x['frame'])
            
            for start in range(0, len(frames) - 10 + 1, 5):
                seq = frames[start:start + 10]
                mean_depth = np.mean([f['depth'] for f in seq])
                
                # Build features
                features = []
                for f in seq:
                    x1, y1, x2, y2 = f['bbox']
                    h = max(y2 - y1, 1)
                    w = max(x2 - x1, 1)
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    H_real = 1.52 if f['type'] == 'Car' else 2.20
                    z_pin = (f['focal'] * H_real) / h
                    features.append([h/200, w/300, cx/1200, cy/400, w/h, h*w/50000, z_pin/50])
                
                features = np.array(features, dtype=np.float32)
                derivs = np.zeros_like(features)
                derivs[1:] = features[1:] - features[:-1]
                full_features = np.concatenate([features, derivs], axis=1)
                
                sample = {
                    'features': full_features,
                    'sequence': seq,
                    'mean_depth': mean_depth,
                    'focal': focal
                }
                
                if mean_depth < 10:
                    samples['close'].append(sample)
                elif mean_depth < 30:
                    samples['medium'].append(sample)
                else:
                    samples['far'].append(sample)
    
    return samples


def run_midas(sample):
    """Run MiDaS on a sequence."""
    inv_depths = []
    gt_depths = []
    
    for frame in sample['sequence']:
        img = cv2.imread(frame['img_path'])
        if img is None:
            return None, None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        input_batch = transform(img).to(device)
        with torch.no_grad():
            pred = midas(input_batch)
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=img.shape[:2], mode="bicubic", align_corners=False
            ).squeeze()
        
        depth_map = pred.cpu().numpy()
        x1, y1, x2, y2 = [int(c) for c in frame['bbox']]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cy = max(0, min(cy, depth_map.shape[0] - 1))
        cx = max(0, min(cx, depth_map.shape[1] - 1))
        
        inv_depths.append(depth_map[cy, cx])
        gt_depths.append(frame['depth'])
    
    inv_depths = np.array(inv_depths)
    gt_depths = np.array(gt_depths)
    
    # Median scaling
    rel = 1.0 / (inv_depths + 1e-6)
    scale = np.median(gt_depths) / np.median(rel)
    return rel * scale, gt_depths


def run_tbd(sample):
    """Run TBD-Net on a sequence."""
    features = torch.FloatTensor(sample['features']).unsqueeze(0).to(device)
    gt_depths = np.array([f['depth'] for f in sample['sequence']])
    
    with torch.no_grad():
        pred_d, pred_v, unc = tbd_model(features)
    
    return pred_d.squeeze().cpu().numpy(), pred_v.squeeze().cpu().numpy(), unc.squeeze().cpu().numpy(), gt_depths


# ==============================================================================
# PLOT FUNCTIONS
# ==============================================================================
def create_comparison_plot(sample, distance_label, idx):
    """Create side-by-side comparison plot for MiDaS vs TBD-Net."""
    
    # Run both models
    midas_depth, gt_depths = run_midas(sample)
    tbd_depth, tbd_vel, tbd_unc, _ = run_tbd(sample)
    
    if midas_depth is None:
        print(f"  Failed to process {distance_label} sample {idx}")
        return None
    
    # Compute velocities (from depth differences)
    gt_vel = np.zeros(10)
    gt_vel[1:] = (gt_depths[1:] - gt_depths[:-1]) / 0.1
    
    midas_vel = np.zeros(10)
    midas_vel[1:] = (midas_depth[1:] - midas_depth[:-1]) / 0.1
    
    # Errors
    midas_err = np.abs(midas_depth - gt_depths)
    tbd_err = np.abs(tbd_depth - gt_depths)
    
    frames = np.arange(10)
    
    # Colors
    c_gt = '#2c3e50'      # Dark blue-gray for ground truth
    c_midas = '#e74c3c'   # Red for MiDaS
    c_tbd = '#3498db'     # Blue for TBD-Net
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(f'{distance_label} Distance Sample', fontsize=16, fontweight='bold', y=0.98)
    
    # --- Top Left: Depth Estimation ---
    ax = axes[0, 0]
    ax.plot(frames, gt_depths, 'o-', color=c_gt, lw=2.5, markersize=8, label='Ground Truth')
    ax.plot(frames, midas_depth, 's--', color=c_midas, lw=2, markersize=6, label='MiDaS')
    ax.plot(frames, tbd_depth, '^-', color=c_tbd, lw=2, markersize=6, label='TBD-Net')
    ax.set_xlabel('Frame')
    ax.set_ylabel('Depth [m]')
    ax.set_title('Depth Estimation')
    ax.legend(loc='best')
    ax.set_xlim(-0.5, 9.5)
    
    # --- Top Right: Depth Error ---
    ax = axes[0, 1]
    width = 0.35
    x = frames
    ax.bar(x - width/2, midas_err, width, color=c_midas, label='MiDaS', edgecolor='black', alpha=0.8)
    ax.bar(x + width/2, tbd_err, width, color=c_tbd, label='TBD-Net', edgecolor='black', alpha=0.8)
    ax.set_xlabel('Frame')
    ax.set_ylabel('Absolute Error [m]')
    ax.set_title('Depth Error')
    ax.legend(loc='best')
    ax.set_xlim(-0.5, 9.5)
    
    # Add MAE text
    midas_mae = midas_err.mean()
    tbd_mae = tbd_err.mean()
    ax.text(0.98, 0.95, f'MiDaS MAE: {midas_mae:.2f}m\nTBD-Net MAE: {tbd_mae:.2f}m', 
            transform=ax.transAxes, ha='right', va='top', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # --- Bottom Left: Velocity Estimation ---
    ax = axes[1, 0]
    ax.plot(frames, gt_vel, 'o-', color=c_gt, lw=2.5, markersize=8, label='Ground Truth')
    ax.plot(frames, midas_vel, 's--', color=c_midas, lw=2, markersize=6, label='MiDaS')
    ax.plot(frames, tbd_vel, '^-', color=c_tbd, lw=2, markersize=6, label='TBD-Net')
    ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Frame')
    ax.set_ylabel('Velocity [m/s]')
    ax.set_title('Velocity Estimation')
    ax.legend(loc='best')
    ax.set_xlim(-0.5, 9.5)
    
    # --- Bottom Right: Summary Stats ---
    ax = axes[1, 1]
    ax.axis('off')
    
    # Compute stats
    midas_vel_mae = np.abs(midas_vel[1:] - gt_vel[1:]).mean()
    tbd_vel_mae = np.abs(tbd_vel[1:] - gt_vel[1:]).mean()
    
    mean_gt = gt_depths.mean()
    
    stats_text = f"""
    Sample Statistics
    {'─'*30}
    
    Mean Ground Truth Depth: {mean_gt:.1f} m
    
    Depth MAE:
      • MiDaS:   {midas_mae:.2f} m
      • TBD-Net: {tbd_mae:.2f} m
    
    Velocity MAE:
      • MiDaS:   {midas_vel_mae:.2f} m/s
      • TBD-Net: {tbd_vel_mae:.2f} m/s
    
    Winner: {'TBD-Net' if tbd_mae < midas_mae else 'MiDaS'}
    Improvement: {abs(midas_mae - tbd_mae) / max(midas_mae, tbd_mae) * 100:.1f}%
    """
    
    ax.text(0.1, 0.9, stats_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#f8f9fa', edgecolor='#dee2e6'))
    
    plt.tight_layout()
    
    filename = f"{distance_label.lower()}_comparison.png"
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  Saved: {filepath}")
    return filepath


def create_overall_summary_plot(all_results):
    """Create overall summary visualization."""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('MiDaS vs TBD-Net Overall Comparison', fontsize=16, fontweight='bold')
    
    c_midas = '#e74c3c'
    c_tbd = '#3498db'
    
    # --- (0,0) MAE by Distance ---
    ax = axes[0, 0]
    distances = ['Close', 'Medium', 'Far']
    midas_maes = [all_results[d]['midas_mae'] for d in ['close', 'medium', 'far']]
    tbd_maes = [all_results[d]['tbd_mae'] for d in ['close', 'medium', 'far']]
    
    x = np.arange(3)
    width = 0.35
    ax.bar(x - width/2, midas_maes, width, color=c_midas, label='MiDaS', edgecolor='black')
    ax.bar(x + width/2, tbd_maes, width, color=c_tbd, label='TBD-Net', edgecolor='black')
    ax.set_xticks(x)
    ax.set_xticklabels(distances)
    ax.set_ylabel('Depth MAE [m]')
    ax.set_title('Depth Error by Distance')
    ax.legend()
    
    # --- (0,1) Velocity MAE by Distance ---
    ax = axes[0, 1]
    midas_vel = [all_results[d]['midas_vel_mae'] for d in ['close', 'medium', 'far']]
    tbd_vel = [all_results[d]['tbd_vel_mae'] for d in ['close', 'medium', 'far']]
    
    ax.bar(x - width/2, midas_vel, width, color=c_midas, label='MiDaS', edgecolor='black')
    ax.bar(x + width/2, tbd_vel, width, color=c_tbd, label='TBD-Net', edgecolor='black')
    ax.set_xticks(x)
    ax.set_xticklabels(distances)
    ax.set_ylabel('Velocity MAE [m/s]')
    ax.set_title('Velocity Error by Distance')
    ax.legend()
    
    # --- (0,2) Scatter: Predicted vs True ---
    ax = axes[0, 2]
    for d in ['close', 'medium', 'far']:
        gt = all_results[d]['gt']
        tbd = all_results[d]['tbd']
        ax.scatter(gt, tbd, alpha=0.6, s=30, label=d.capitalize())
    
    lims = [0, max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, 'k--', lw=1.5, alpha=0.7)
    ax.set_xlabel('True Depth [m]')
    ax.set_ylabel('TBD-Net Predicted [m]')
    ax.set_title('TBD-Net Predictions')
    ax.legend()
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    
    # --- (1,0) Error Distribution ---
    ax = axes[1, 0]
    all_midas_err = np.concatenate([all_results[d]['midas_err'] for d in ['close', 'medium', 'far']])
    all_tbd_err = np.concatenate([all_results[d]['tbd_err'] for d in ['close', 'medium', 'far']])
    
    ax.hist(all_midas_err, bins=30, alpha=0.6, color=c_midas, label='MiDaS', edgecolor='black')
    ax.hist(all_tbd_err, bins=30, alpha=0.6, color=c_tbd, label='TBD-Net', edgecolor='black')
    ax.set_xlabel('Depth Error [m]')
    ax.set_ylabel('Count')
    ax.set_title('Error Distribution')
    ax.legend()
    ax.set_xlim(0, 15)
    
    # --- (1,1) Improvement Percentage ---
    ax = axes[1, 1]
    improvements = []
    for d in ['close', 'medium', 'far']:
        m_mae = all_results[d]['midas_mae']
        t_mae = all_results[d]['tbd_mae']
        imp = (m_mae - t_mae) / m_mae * 100
        improvements.append(imp)
    
    colors = [c_tbd if imp > 0 else c_midas for imp in improvements]
    bars = ax.bar(distances, improvements, color=colors, edgecolor='black')
    ax.axhline(y=0, color='black', linestyle='-', lw=0.5)
    ax.set_ylabel('TBD-Net Improvement [%]')
    ax.set_title('TBD-Net vs MiDaS Improvement')
    
    for bar, val in zip(bars, improvements):
        ypos = val + 2 if val > 0 else val - 5
        ax.text(bar.get_x() + bar.get_width()/2, ypos, f'{val:.1f}%', ha='center', fontsize=11, fontweight='bold')
    
    # --- (1,2) Summary Table ---
    ax = axes[1, 2]
    ax.axis('off')
    
    overall_midas = np.mean([all_results[d]['midas_mae'] for d in ['close', 'medium', 'far']])
    overall_tbd = np.mean([all_results[d]['tbd_mae'] for d in ['close', 'medium', 'far']])
    
    summary = f"""
    Overall Results
    {'═'*35}
    
    Depth MAE:
      MiDaS:   {overall_midas:.2f} m
      TBD-Net: {overall_tbd:.2f} m
    
    Winner: {'TBD-Net' if overall_tbd < overall_midas else 'MiDaS'}
    
    Overall Improvement:
      {abs(overall_midas - overall_tbd) / overall_midas * 100:.1f}%
    
    {'═'*35}
    Model Parameters:
      MiDaS:   ~100M
      TBD-Net: ~150K
    """
    
    ax.text(0.1, 0.9, summary, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#f8f9fa', edgecolor='#dee2e6'))
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "overall_summary.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {filepath}")
    return filepath


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    print("\n" + "="*60)
    print("LOADING TEST DATA")
    print("="*60)
    
    samples = load_test_sequences()
    print(f"\nSamples found:")
    print(f"  Close:  {len(samples['close'])}")
    print(f"  Medium: {len(samples['medium'])}")
    print(f"  Far:    {len(samples['far'])}")
    
    # Select best samples (ones with good image coverage)
    print("\n" + "="*60)
    print("CREATING COMPARISON PLOTS")
    print("="*60)
    
    created_files = []
    all_results = {}
    
    for dist_name, dist_label in [('close', 'Close'), ('medium', 'Medium'), ('far', 'Far')]:
        print(f"\n{dist_label} distance samples...")
        
        # Find a good sample
        for idx, sample in enumerate(samples[dist_name][:20]):
            filepath = create_comparison_plot(sample, dist_label, idx)
            if filepath:
                created_files.append(filepath)
                
                # Store results for summary
                midas_depth, gt = run_midas(sample)
                tbd_depth, tbd_vel, _, _ = run_tbd(sample)
                gt_vel = np.zeros(10)
                gt_vel[1:] = (gt[1:] - gt[:-1]) / 0.1
                midas_vel = np.zeros(10)
                midas_vel[1:] = (midas_depth[1:] - midas_depth[:-1]) / 0.1
                
                all_results[dist_name] = {
                    'gt': gt,
                    'midas': midas_depth,
                    'tbd': tbd_depth,
                    'midas_err': np.abs(midas_depth - gt),
                    'tbd_err': np.abs(tbd_depth - gt),
                    'midas_mae': np.abs(midas_depth - gt).mean(),
                    'tbd_mae': np.abs(tbd_depth - gt).mean(),
                    'midas_vel_mae': np.abs(midas_vel[1:] - gt_vel[1:]).mean(),
                    'tbd_vel_mae': np.abs(tbd_vel[1:] - gt_vel[1:]).mean(),
                }
                break
    
    # Create overall summary
    print("\nCreating overall summary...")
    summary_path = create_overall_summary_plot(all_results)
    created_files.append(summary_path)
    
    # Copy existing plots
    print("\n" + "="*60)
    print("COPYING EXISTING PLOTS")
    print("="*60)
    
    existing_plots = [
        "outputs/midas_vs_tbd_final.png",
        "outputs/static_vs_temporal_comparison.png",
    ]
    
    for src in existing_plots:
        if os.path.exists(src):
            dst = os.path.join(OUTPUT_DIR, os.path.basename(src))
            shutil.copy(src, dst)
            created_files.append(dst)
            print(f"  Copied: {dst}")
    
    # List all files
    print("\n" + "="*60)
    print("ALL CREATED FILES")
    print("="*60)
    
    all_files = sorted(os.listdir(OUTPUT_DIR))
    for f in all_files:
        print(f"  • {f}")
    
    # Open files
    print("\n" + "="*60)
    print("OPENING PLOTS")
    print("="*60)
    
    for filepath in created_files:
        if os.path.exists(filepath):
            print(f"  Opening: {filepath}")
            subprocess.run(['open', filepath], check=False)
    
    print("\n" + "="*60)
    print("DONE!")
    print(f"All plots saved to: {OUTPUT_DIR}/")
    print("="*60)


if __name__ == "__main__":
    main()
