"""
Main Pipeline: Monocular Object Tracking and Speed Estimation

This script implements the complete pipeline for:
1. Loading KITTI tracking sequences
2. Running YOLOv8 detection on each frame
3. Applying Temporal Geometric Kalman Filter for depth/velocity estimation
4. Evaluating against ground truth
5. Generating output videos and metrics

Usage:
    python main.py --kitti_path /path/to/kitti/tracking --sequence 0

Author: [Your Name]
Course: Advanced System Modeling - Control Systems Engineering
"""

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import argparse

# Import our modules
from src.kalman_tracker import MultiObjectKalmanTracker
from src.kitti_loader import KITTITrackingLoader


def run_pipeline(kitti_path, sequence_id=0, output_dir='outputs', 
                 use_pretrained_yolo=True, visualize=True):
    """
    Run the complete tracking and speed estimation pipeline.
    
    Args:
        kitti_path: Path to KITTI tracking folder
        sequence_id: Sequence number (0-20)
        output_dir: Directory for outputs
        use_pretrained_yolo: If True, use YOLOv8. If False, use GT detections.
        visualize: Whether to display frames during processing
    
    Returns:
        dict: Results including metrics and track data
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # =========================================================================
    # STEP 1: Load KITTI Sequence
    # =========================================================================
    print("=" * 60)
    print(f"STEP 1: Loading KITTI Sequence {sequence_id:04d}")
    print("=" * 60)
    
    loader = KITTITrackingLoader(kitti_path, sequence_id)
    focal_length = loader.get_focal_length()
    
    print(f"  Focal length: {focal_length:.2f} pixels")
    print(f"  Number of frames: {len(loader)}")
    print(f"  Frame rate: 10 Hz (dt=0.1s)")
    
    # =========================================================================
    # STEP 2: Initialize Detector (YOLOv8 or GT)
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 2: Initializing Object Detector")
    print("=" * 60)
    
    model = None
    if use_pretrained_yolo:
        try:
            from ultralytics import YOLO
            model = YOLO('yolov8n.pt')  # Nano model for speed
            print("  Loaded YOLOv8n detector")
        except ImportError:
            print("  WARNING: ultralytics not installed, using GT detections")
            use_pretrained_yolo = False
    
    if not use_pretrained_yolo:
        print("  Using ground truth detections (for debugging)")
    
    # =========================================================================
    # STEP 3: Initialize Kalman Tracker
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 3: Initializing Temporal Geometric State Estimator")
    print("=" * 60)
    
    # Get average car height for pinhole model
    avg_car_height = loader.get_real_height('Car')
    print(f"  Assumed vehicle height: {avg_car_height:.2f} m")
    
    tracker = MultiObjectKalmanTracker(
        focal_length=focal_length,
        real_height=avg_car_height,
        dt=0.1,           # 10 Hz
        max_age=30,       # Keep track alive for 3 seconds
        min_hits=3,       # Confirm after 3 consecutive hits
        iou_threshold=0.3
    )
    
    print(f"  Kalman Filter parameters:")
    print(f"    - State: [Z, Vz, y, Vy, x, Vx]")
    print(f"    - Process model: Constant Velocity")
    print(f"    - Adaptive R: R(Z) = R_base * (Z/Z_ref)^2")
    
    # =========================================================================
    # STEP 4: Process Frames
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 4: Processing Frames")
    print("=" * 60)
    
    results = []
    video_frames = []
    
    # COCO class IDs for vehicles
    vehicle_classes = [2, 5, 7]  # car, bus, truck
    
    for frame_data in tqdm(loader, desc="Processing"):
        frame_id = frame_data['frame_id']
        image_path = frame_data['image_path']
        gt_vehicles = frame_data['vehicles']
        ego_vel = frame_data['ego_velocity']
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            continue
        
        # =====================================================================
        # DETECTION
        # =====================================================================
        detections = []
        
        if use_pretrained_yolo and model is not None:
            # Run YOLO detection
            yolo_results = model(image, verbose=False)[0]
            
            for box in yolo_results.boxes:
                cls_id = int(box.cls)
                conf = float(box.conf)
                
                # Filter for vehicles with high confidence
                if cls_id in vehicle_classes and conf > 0.5:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    detections.append([x1, y1, x2, y2, conf, cls_id])
        else:
            # Use ground truth as detections
            for obj in gt_vehicles:
                bbox = obj['bbox']
                detections.append(bbox + [1.0, 0])  # conf=1, cls=0
        
        # =====================================================================
        # KALMAN TRACKING & STATE ESTIMATION
        # =====================================================================
        tracks = tracker.update(detections)
        
        # =====================================================================
        # COLLECT RESULTS & VISUALIZE
        # =====================================================================
        frame_results = {
            'frame_id': frame_id,
            'tracks': [],
            'ground_truth': gt_vehicles,
            'ego_velocity': ego_vel,
            'num_detections': len(detections)
        }
        
        # Visualization
        vis_image = image.copy()
        
        for track in tracks:
            track_id = track['track_id']
            Z_est = track['Z']
            speed_kmph = track['speed_kmph']
            Vz = track['Vz']
            
            # Find best matching ground truth
            gt_match = None
            min_depth_diff = float('inf')
            
            for gt in gt_vehicles:
                depth_diff = abs(gt['depth'] - Z_est)
                if depth_diff < min_depth_diff and depth_diff < 10:  # Within 10m
                    min_depth_diff = depth_diff
                    gt_match = gt
            
            # Compute errors if GT available
            depth_error = None
            velocity_error = None
            
            if gt_match:
                depth_error = Z_est - gt_match['depth']
                
                # Compute GT velocity
                gt_vel = loader.compute_gt_velocity(
                    gt_match['track_id'], frame_id
                )
                if gt_vel:
                    velocity_error = abs(Vz) - gt_vel['speed_rel']
            
            # Store track results
            frame_results['tracks'].append({
                'track_id': track_id,
                'depth_est': Z_est,
                'Vz_est': Vz,
                'speed_est_mps': track['speed_mps'],
                'speed_est_kmph': speed_kmph,
                'depth_error': depth_error,
                'velocity_error': velocity_error,
                'gt_track_id': gt_match['track_id'] if gt_match else None,
                'gt_depth': gt_match['depth'] if gt_match else None,
            })
            
            # =====================================================================
            # VISUALIZATION
            # =====================================================================
            # Reconstruct approximate bbox from state
            cx = int(track['x'])
            cy = int(track['y'])
            h_approx = int((focal_length * avg_car_height) / max(Z_est, 5))
            w_approx = int(h_approx * 1.6)
            
            x1 = max(0, cx - w_approx // 2)
            y1 = max(0, cy - h_approx // 2)
            x2 = min(image.shape[1], cx + w_approx // 2)
            y2 = min(image.shape[0], cy + h_approx // 2)
            
            # Color based on track ID
            color = plt.cm.tab10(track_id % 10)[:3]
            color = tuple(int(c * 255) for c in color)
            
            # Draw bounding box
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            # Draw info text
            info_lines = [
                f"ID:{track_id}",
                f"D:{Z_est:.1f}m",
                f"V:{speed_kmph:.1f}km/h"
            ]
            
            for i, line in enumerate(info_lines):
                cv2.putText(vis_image, line, 
                           (x1, y1 - 10 - i * 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Draw GT bbox if available
            if gt_match:
                gt_bbox = gt_match['bbox']
                cv2.rectangle(vis_image, 
                            (int(gt_bbox[0]), int(gt_bbox[1])),
                            (int(gt_bbox[2]), int(gt_bbox[3])),
                            (255, 255, 255), 1)  # White for GT
        
        # Draw frame info
        info_text = f"Frame: {frame_id} | Tracks: {len(tracks)} | Ego: {ego_vel:.1f}m/s"
        cv2.putText(vis_image, info_text, (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        results.append(frame_results)
        video_frames.append(vis_image)
        
        # Display
        if visualize:
            cv2.imshow('Monocular Tracking', vis_image)
            key = cv2.waitKey(1)
            if key == ord('q'):
                break
            elif key == ord('p'):
                cv2.waitKey(0)  # Pause
    
    cv2.destroyAllWindows()
    
    # =========================================================================
    # STEP 5: Save Outputs
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 5: Saving Outputs")
    print("=" * 60)
    
    # Save video
    if video_frames:
        h, w = video_frames[0].shape[:2]
        video_path = output_path / f'tracking_seq{sequence_id:04d}.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_out = cv2.VideoWriter(str(video_path), fourcc, 10, (w, h))
        
        for frame in video_frames:
            video_out.write(frame)
        video_out.release()
        print(f"  Saved video: {video_path}")
    
    # =========================================================================
    # STEP 6: Compute Metrics
    # =========================================================================
    metrics = compute_metrics(results, output_path, sequence_id)
    
    return {
        'results': results,
        'metrics': metrics,
        'video_path': str(video_path) if video_frames else None
    }


def compute_metrics(results, output_path, sequence_id):
    """
    Compute evaluation metrics and generate plots.
    
    Metrics:
    - Depth RMSE, MAE
    - Velocity RMSE, MAE
    - Tracking statistics
    """
    print("\n" + "=" * 60)
    print("STEP 6: Computing Evaluation Metrics")
    print("=" * 60)
    
    depth_errors = []
    velocity_errors = []
    depth_estimates = []
    depth_ground_truths = []
    
    for frame_result in results:
        for track in frame_result['tracks']:
            if track['depth_error'] is not None:
                depth_errors.append(abs(track['depth_error']))
                depth_estimates.append(track['depth_est'])
                depth_ground_truths.append(track['gt_depth'])
            
            if track['velocity_error'] is not None:
                velocity_errors.append(abs(track['velocity_error']))
    
    # Compute statistics
    metrics = {}
    
    if depth_errors:
        depth_errors = np.array(depth_errors)
        metrics['depth_rmse'] = np.sqrt(np.mean(depth_errors**2))
        metrics['depth_mae'] = np.mean(depth_errors)
        metrics['depth_median'] = np.median(depth_errors)
        metrics['depth_std'] = np.std(depth_errors)
        metrics['num_depth_samples'] = len(depth_errors)
    else:
        metrics['depth_rmse'] = float('nan')
        metrics['depth_mae'] = float('nan')
    
    if velocity_errors:
        velocity_errors = np.array(velocity_errors)
        metrics['velocity_rmse'] = np.sqrt(np.mean(velocity_errors**2))
        metrics['velocity_mae'] = np.mean(velocity_errors)
        metrics['velocity_median'] = np.median(velocity_errors)
        metrics['velocity_std'] = np.std(velocity_errors)
        metrics['num_velocity_samples'] = len(velocity_errors)
    else:
        metrics['velocity_rmse'] = float('nan')
        metrics['velocity_mae'] = float('nan')
    
    # Print metrics
    print("\n  ╔══════════════════════════════════════════════╗")
    print(f"  ║        EVALUATION METRICS - Seq {sequence_id:04d}         ║")
    print("  ╠══════════════════════════════════════════════╣")
    print(f"  ║  DEPTH ESTIMATION                            ║")
    print(f"  ║    RMSE:   {metrics.get('depth_rmse', float('nan')):8.3f} m                   ║")
    print(f"  ║    MAE:    {metrics.get('depth_mae', float('nan')):8.3f} m                   ║")
    print(f"  ║    Median: {metrics.get('depth_median', float('nan')):8.3f} m                   ║")
    print(f"  ║    Samples: {metrics.get('num_depth_samples', 0):6d}                      ║")
    print("  ╠══════════════════════════════════════════════╣")
    print(f"  ║  VELOCITY ESTIMATION                         ║")
    print(f"  ║    RMSE:   {metrics.get('velocity_rmse', float('nan')):8.3f} m/s                 ║")
    print(f"  ║    MAE:    {metrics.get('velocity_mae', float('nan')):8.3f} m/s                 ║")
    print(f"  ║    Median: {metrics.get('velocity_median', float('nan')):8.3f} m/s                 ║")
    print(f"  ║    Samples: {metrics.get('num_velocity_samples', 0):6d}                      ║")
    print("  ╚══════════════════════════════════════════════╝")
    
    # Save metrics
    metrics_path = output_path / f'metrics_seq{sequence_id:04d}.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Saved metrics: {metrics_path}")
    
    # =========================================================================
    # Generate Plots
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Evaluation Results - KITTI Sequence {sequence_id:04d}', fontsize=14)
    
    # Plot 1: Depth Error Distribution
    if depth_errors.size > 0:
        ax = axes[0, 0]
        ax.hist(depth_errors, bins=30, edgecolor='black', alpha=0.7)
        ax.axvline(metrics['depth_mae'], color='r', linestyle='--', 
                  label=f'MAE={metrics["depth_mae"]:.2f}m')
        ax.axvline(metrics['depth_rmse'], color='g', linestyle='--',
                  label=f'RMSE={metrics["depth_rmse"]:.2f}m')
        ax.set_xlabel('Depth Error (m)')
        ax.set_ylabel('Count')
        ax.set_title('Depth Error Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot 2: Velocity Error Distribution
    if velocity_errors.size > 0:
        ax = axes[0, 1]
        ax.hist(velocity_errors, bins=30, edgecolor='black', alpha=0.7, color='orange')
        ax.axvline(metrics['velocity_mae'], color='r', linestyle='--',
                  label=f'MAE={metrics["velocity_mae"]:.2f}m/s')
        ax.axvline(metrics['velocity_rmse'], color='g', linestyle='--',
                  label=f'RMSE={metrics["velocity_rmse"]:.2f}m/s')
        ax.set_xlabel('Velocity Error (m/s)')
        ax.set_ylabel('Count')
        ax.set_title('Velocity Error Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot 3: Estimated vs Ground Truth Depth
    if depth_estimates:
        ax = axes[1, 0]
        ax.scatter(depth_ground_truths, depth_estimates, alpha=0.5, s=10)
        max_depth = max(max(depth_ground_truths), max(depth_estimates))
        ax.plot([0, max_depth], [0, max_depth], 'r--', label='Perfect')
        ax.set_xlabel('Ground Truth Depth (m)')
        ax.set_ylabel('Estimated Depth (m)')
        ax.set_title('Depth: Estimated vs Ground Truth')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    # Plot 4: Depth Error vs Distance
    if depth_errors.size > 0 and depth_ground_truths:
        ax = axes[1, 1]
        ax.scatter(depth_ground_truths, depth_errors, alpha=0.5, s=10, c='purple')
        ax.set_xlabel('Ground Truth Depth (m)')
        ax.set_ylabel('Absolute Depth Error (m)')
        ax.set_title('Depth Error vs Distance')
        ax.grid(True, alpha=0.3)
        
        # Fit trend line
        z = np.polyfit(depth_ground_truths, list(depth_errors), 2)
        p = np.poly1d(z)
        x_trend = np.linspace(min(depth_ground_truths), max(depth_ground_truths), 100)
        ax.plot(x_trend, p(x_trend), 'r-', label='Trend', linewidth=2)
        ax.legend()
    
    plt.tight_layout()
    
    plot_path = output_path / f'evaluation_seq{sequence_id:04d}.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved plots: {plot_path}")
    
    return metrics


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Monocular Object Tracking and Speed Estimation',
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        '--kitti_path', 
        type=str, 
        required=True,
        help='Path to KITTI tracking folder'
    )
    
    parser.add_argument(
        '--sequence', 
        type=int, 
        default=0,
        help='Sequence ID (0-20 for training)'
    )
    
    parser.add_argument(
        '--output', 
        type=str, 
        default='outputs',
        help='Output directory'
    )
    
    parser.add_argument(
        '--no-yolo',
        action='store_true',
        help='Use GT detections instead of YOLO'
    )
    
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Disable visualization window'
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("    MONOCULAR OBJECT TRACKING & SPEED ESTIMATION")
    print("    Temporal Geometric State Estimator + Kalman Filter")
    print("=" * 60)
    
    results = run_pipeline(
        kitti_path=args.kitti_path,
        sequence_id=args.sequence,
        output_dir=args.output,
        use_pretrained_yolo=not args.no_yolo,
        visualize=not args.no_display
    )
    
    print("\n" + "=" * 60)
    print("    PIPELINE COMPLETE")
    print("=" * 60)
    
    if results['video_path']:
        print(f"\n  Output video: {results['video_path']}")
    
    print(f"\n  Final metrics:")
    print(f"    Depth RMSE:    {results['metrics'].get('depth_rmse', 'N/A'):.3f} m")
    print(f"    Velocity RMSE: {results['metrics'].get('velocity_rmse', 'N/A'):.3f} m/s")
    
    return results


if __name__ == '__main__':
    main()
