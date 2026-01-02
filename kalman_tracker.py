"""
Temporal Geometric State Estimator using Pinhole Measurement Model

This module implements a custom Kalman Filter for monocular depth and velocity 
estimation in autonomous driving scenarios. This is the core control-theoretic 
contribution that fuses neural network perception with geometric constraints.

Author: [Your Name]
Course: Advanced System Modeling - Control Systems Engineering
"""

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


class PinholeKalmanTracker:
    """
    Kalman Filter for monocular depth and velocity estimation using pinhole camera geometry.
    
    State Vector: x = [Z, Vz, y, Vy, x, Vx]^T
        - Z:  Depth (distance from camera) in meters
        - Vz: Radial velocity (approaching/receding) in m/s
        - y:  Vertical position in image plane
        - Vy: Vertical velocity
        - x:  Horizontal position in image plane  
        - Vx: Horizontal velocity
    
    Measurement Model (Pinhole Geometry):
        Z = f * H_real / h_pixel
    
    Process Model (Constant Velocity):
        x_{k+1} = F * x_k + w_k
    
    The key innovation is the ADAPTIVE MEASUREMENT COVARIANCE:
        R(Z) = R_base * (Z / Z_ref)^2
    
    This accounts for the heteroscedastic noise property of the pinhole model,
    where measurement uncertainty grows quadratically with distance.
    """
    
    def __init__(self, focal_length, real_height=1.5, dt=0.1):
        """
        Initialize the Pinhole-Kalman Tracker.
        
        Args:
            focal_length (float): Camera focal length in pixels (from KITTI calibration)
            real_height (float): Assumed real-world object height in meters (1.5m default for cars)
            dt (float): Time step between frames (0.1s for 10Hz KITTI)
        """
        self.f = focal_length
        self.H_real = real_height
        self.dt = dt
        
        # Initialize 6-dimensional Kalman Filter
        self.kf = KalmanFilter(dim_x=6, dim_z=3)
        
        # ============================================================
        # STATE TRANSITION MATRIX F (Constant Velocity Model)
        # ============================================================
        # x_{k+1} = F * x_k
        # 
        # [Z ]     [1  dt  0  0   0  0 ] [Z ]
        # [Vz]     [0  1   0  0   0  0 ] [Vz]
        # [y ]  =  [0  0   1  dt  0  0 ] [y ]
        # [Vy]     [0  0   0  1   0  0 ] [Vy]
        # [x ]     [0  0   0  0   1  dt] [x ]
        # [Vx]     [0  0   0  0   0  1 ] [Vx]
        # ============================================================
        self.kf.F = np.array([
            [1, dt, 0, 0,  0, 0 ],
            [0, 1,  0, 0,  0, 0 ],
            [0, 0,  1, dt, 0, 0 ],
            [0, 0,  0, 1,  0, 0 ],
            [0, 0,  0, 0,  1, dt],
            [0, 0,  0, 0,  0, 1 ]
        ])
        
        # ============================================================
        # MEASUREMENT MATRIX H
        # ============================================================
        # We observe: [Z, y, x] from the pinhole model and bbox centroid
        # z_k = H * x_k
        # ============================================================
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0],  # Observe Z (depth from pinhole)
            [0, 0, 1, 0, 0, 0],  # Observe y (bbox center y)
            [0, 0, 0, 0, 1, 0]   # Observe x (bbox center x)
        ])
        
        # ============================================================
        # PROCESS NOISE COVARIANCE Q
        # ============================================================
        # Represents uncertainty in the constant velocity model
        # Higher Q = more trust in measurements, less smooth predictions
        # ============================================================
        q_pos = 0.1   # Position process noise
        q_vel = 0.5   # Velocity process noise (higher - velocity changes more)
        
        self.kf.Q = np.diag([
            q_pos,  # Z position
            q_vel,  # Z velocity  
            q_pos,  # y position
            q_vel,  # y velocity
            q_pos,  # x position
            q_vel   # x velocity
        ])
        
        # ============================================================
        # BASE MEASUREMENT NOISE COVARIANCE R
        # ============================================================
        # This will be scaled adaptively based on predicted depth
        # R_base represents uncertainty at reference distance
        # ============================================================
        self.R_base = np.diag([
            2.0,   # Z measurement uncertainty (meters)
            5.0,   # y measurement uncertainty (pixels)
            5.0    # x measurement uncertainty (pixels)
        ])
        
        # Reference depth for adaptive R scaling
        self.Z_ref = 25.0  # meters (mid-range)
        
        # ============================================================
        # INITIAL STATE COVARIANCE P
        # ============================================================
        # High initial uncertainty (100) since we don't know initial state
        # ============================================================
        self.kf.P = np.eye(6) * 100
        
        # Track metadata
        self.initialized = False
        self.track_id = None
        self.age = 0
        self.hits = 0
        self.time_since_update = 0
        self.history = []  # Store state history for analysis
        
    def pinhole_depth(self, bbox_height):
        """
        Compute depth from bounding box height using the pinhole camera model.
        
        Pinhole Model: Z = f * H_real / h_pixel
        
        Where:
            Z: Depth (distance from camera)
            f: Focal length in pixels
            H_real: Real-world object height (meters)
            h_pixel: Bounding box height in pixels
        
        Args:
            bbox_height (float): Height of bounding box in pixels
            
        Returns:
            float: Estimated depth in meters, or None if invalid
        """
        if bbox_height <= 0:
            return None
        return (self.f * self.H_real) / bbox_height
    
    def depth_uncertainty(self, Z, delta_h=1.0):
        """
        Compute theoretical depth uncertainty due to pixel discretization.
        
        The derivative of Z w.r.t. h gives us sensitivity to pixel errors:
        dZ/dh = -f * H_real / h^2 = -Z^2 / (f * H_real)
        
        For delta_h = 1 pixel error:
        delta_Z ≈ |dZ/dh| * delta_h = Z^2 * delta_h / (f * H_real)
        
        This shows that depth uncertainty grows QUADRATICALLY with distance!
        
        Args:
            Z: Current depth estimate
            delta_h: Pixel discretization (default 1 pixel)
            
        Returns:
            float: Estimated depth uncertainty in meters
        """
        return (Z ** 2 * delta_h) / (self.f * self.H_real)
    
    def adaptive_R(self, predicted_Z):
        """
        Compute adaptive measurement covariance based on predicted depth.
        
        KEY INNOVATION: The pinhole model has heteroscedastic noise - 
        measurement variance increases with distance. We account for this
        by scaling R with the square of normalized depth:
        
        R(Z) = R_base * (Z / Z_ref)^2
        
        This is a principled approach from control theory that acknowledges
        the non-constant noise properties of the measurement model.
        
        Args:
            predicted_Z (float): Predicted depth from Kalman prediction step
            
        Returns:
            np.ndarray: Scaled 3x3 measurement covariance matrix
        """
        # Prevent division by zero and unreasonable scaling
        predicted_Z = max(predicted_Z, 5.0)  # Minimum 5m
        
        # Quadratic scaling factor
        scale = (predicted_Z / self.Z_ref) ** 2
        
        # Clamp scale to prevent extreme values
        scale = min(scale, 10.0)  # Maximum 10x scaling
        
        return self.R_base * scale
    
    def initialize(self, bbox, track_id):
        """
        Initialize the tracker with the first detection.
        
        Args:
            bbox (list): [x1, y1, x2, y2] bounding box coordinates
            track_id (int): Unique identifier for this track
        """
        x1, y1, x2, y2 = bbox
        h = y2 - y1  # Bounding box height
        cx = (x1 + x2) / 2  # Center x
        cy = (y1 + y2) / 2  # Center y
        
        # Compute initial depth from pinhole model
        Z = self.pinhole_depth(h)
        if Z is None or Z <= 0 or Z > 100:
            Z = 30.0  # Default fallback for invalid measurements
        
        # Initialize state vector
        # Initial velocities are 0 (unknown at first frame)
        self.kf.x = np.array([
            Z,    # Initial depth
            0.0,  # Initial radial velocity (unknown)
            cy,   # y position (bbox center)
            0.0,  # y velocity (unknown)
            cx,   # x position (bbox center)
            0.0   # x velocity (unknown)
        ]).reshape(-1, 1)
        
        self.track_id = track_id
        self.initialized = True
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        
        # Store initial state
        self.history.append(self.kf.x.flatten().copy())
        
    def predict(self):
        """
        Predict the next state using the constant velocity model.
        
        This is the TIME UPDATE (prediction) step of the Kalman Filter:
        x_{k|k-1} = F * x_{k-1|k-1}
        P_{k|k-1} = F * P_{k-1|k-1} * F^T + Q
        
        Returns:
            np.ndarray: Predicted state vector [Z, Vz, y, Vy, x, Vx]
        """
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return self.kf.x.flatten()
    
    def update(self, bbox):
        """
        Update the state with a new measurement.
        
        This is the MEASUREMENT UPDATE (correction) step of the Kalman Filter:
        1. Compute Kalman gain: K = P * H^T * (H * P * H^T + R)^{-1}
        2. Update state: x = x + K * (z - H * x)
        3. Update covariance: P = (I - K * H) * P
        
        The key innovation here is using ADAPTIVE R based on predicted depth.
        
        Args:
            bbox (list): [x1, y1, x2, y2] detected bounding box
        """
        x1, y1, x2, y2 = bbox
        h = y2 - y1  # Bounding box height
        cx = (x1 + x2) / 2  # Center x
        cy = (y1 + y2) / 2  # Center y
        
        # Compute depth measurement from pinhole model
        Z_measured = self.pinhole_depth(h)
        
        # Validate measurement
        if Z_measured is None or Z_measured <= 0 or Z_measured > 100:
            # Skip invalid measurements - just use prediction
            return
        
        # ============================================================
        # ADAPTIVE MEASUREMENT COVARIANCE
        # ============================================================
        # This is the key control-theoretic contribution!
        # Scale R based on current depth estimate to handle
        # heteroscedastic noise in the pinhole model
        # ============================================================
        predicted_Z = max(self.kf.x[0, 0], 5.0)
        self.kf.R = self.adaptive_R(predicted_Z)
        
        # Construct measurement vector
        z = np.array([Z_measured, cy, cx]).reshape(-1, 1)
        
        # Kalman update step
        self.kf.update(z)
        
        # Update metadata
        self.hits += 1
        self.time_since_update = 0
        
        # Store state history
        self.history.append(self.kf.x.flatten().copy())
        
    def get_state(self):
        """
        Get the current state estimate with derived quantities.
        
        Returns:
            dict: Complete state information including:
                - Z: Depth in meters
                - Vz: Radial velocity in m/s
                - y, x: Image position
                - Vy, Vx: Image velocities
                - speed_mps: Total speed in m/s
                - speed_kmph: Total speed in km/h
                - track_id, age, hits: Track metadata
        """
        x = self.kf.x.flatten()
        
        # Compute total 3D speed magnitude
        # Note: Image velocities are not directly in m/s, this is approximate
        # For more accurate speed, would need proper 3D reconstruction
        speed_3d = np.sqrt(x[1]**2)  # Primarily radial velocity
        
        return {
            'Z': x[0],           # Depth (meters)
            'Vz': x[1],          # Radial velocity (m/s)
            'y': x[2],           # Vertical position (pixels)
            'Vy': x[3],          # Vertical velocity
            'x': x[4],           # Horizontal position (pixels)
            'Vx': x[5],          # Horizontal velocity
            'speed_mps': abs(x[1]),    # Speed magnitude (m/s)
            'speed_kmph': abs(x[1]) * 3.6,  # Speed in km/h
            'track_id': self.track_id,
            'age': self.age,
            'hits': self.hits,
            'covariance': self.kf.P.diagonal().tolist()  # State uncertainties
        }
    
    def get_uncertainty(self):
        """
        Get current state uncertainty (diagonal of P matrix).
        
        Returns:
            dict: Uncertainty values for each state variable
        """
        diag = self.kf.P.diagonal()
        return {
            'sigma_Z': np.sqrt(diag[0]),
            'sigma_Vz': np.sqrt(diag[1]),
            'sigma_y': np.sqrt(diag[2]),
            'sigma_Vy': np.sqrt(diag[3]),
            'sigma_x': np.sqrt(diag[4]),
            'sigma_Vx': np.sqrt(diag[5])
        }


class MultiObjectKalmanTracker:
    """
    Multi-Object Tracker using PinholeKalmanTracker instances.
    
    Manages track lifecycle (creation, association, deletion) for multiple
    objects across video frames. Uses IoU-based Hungarian assignment for
    detection-to-track association.
    """
    
    def __init__(self, focal_length, real_height=1.5, dt=0.1,
                 max_age=30, min_hits=3, iou_threshold=0.3):
        """
        Initialize multi-object tracker.
        
        Args:
            focal_length (float): Camera focal length in pixels
            real_height (float): Assumed object height in meters
            dt (float): Frame time interval in seconds
            max_age (int): Maximum frames to keep unmatched tracker
            min_hits (int): Minimum hits before track is confirmed
            iou_threshold (float): IoU threshold for valid association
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
        """
        Compute Intersection over Union between two bounding boxes.
        
        Args:
            bbox1, bbox2: [x1, y1, x2, y2] format
            
        Returns:
            float: IoU value between 0 and 1
        """
        # Intersection coordinates
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        # Intersection area
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        
        # Union area
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - inter
        
        return inter / (union + 1e-6)
    
    def state_to_bbox(self, tracker):
        """
        Convert tracker state to approximate bounding box for association.
        
        Args:
            tracker: PinholeKalmanTracker instance
            
        Returns:
            list: [x1, y1, x2, y2] approximate bounding box
        """
        state = tracker.get_state()
        Z = max(state['Z'], 5.0)  # Prevent invalid depth
        cx, cy = state['x'], state['y']
        
        # Inverse pinhole to get approximate bbox size
        h_approx = (tracker.f * tracker.H_real) / Z
        w_approx = h_approx * 1.5  # Approximate aspect ratio for cars
        
        return [
            cx - w_approx / 2,
            cy - h_approx / 2,
            cx + w_approx / 2,
            cy + h_approx / 2
        ]
    
    def update(self, detections):
        """
        Update all trackers with new detections.
        
        Steps:
        1. Predict all existing trackers forward
        2. Associate detections to trackers using Hungarian algorithm
        3. Update matched trackers with detections
        4. Create new trackers for unmatched detections
        5. Remove dead trackers
        
        Args:
            detections (list): List of [x1, y1, x2, y2, confidence, class_id]
            
        Returns:
            list: List of confirmed track states
        """
        # Step 1: Predict all trackers forward in time
        for tracker in self.trackers:
            tracker.predict()
        
        # Handle no detections case
        if len(detections) == 0:
            self.trackers = [t for t in self.trackers 
                           if t.time_since_update < self.max_age]
            return [t.get_state() for t in self.trackers 
                   if t.hits >= self.min_hits]
        
        # Extract bounding boxes from detections
        det_bboxes = [d[:4] for d in detections]
        
        # Step 2: Associate detections with trackers
        if len(self.trackers) > 0:
            # Build cost matrix using negative IoU (Hungarian minimizes)
            cost_matrix = np.zeros((len(self.trackers), len(det_bboxes)))
            
            for t_idx, tracker in enumerate(self.trackers):
                pred_bbox = self.state_to_bbox(tracker)
                for d_idx, det_bbox in enumerate(det_bboxes):
                    cost_matrix[t_idx, d_idx] = -self.iou(pred_bbox, det_bbox)
            
            # Hungarian algorithm for optimal assignment
            row_indices, col_indices = linear_sum_assignment(cost_matrix)
            
            # Step 3: Update matched trackers
            matched_det_indices = set()
            for t_idx, d_idx in zip(row_indices, col_indices):
                iou_val = -cost_matrix[t_idx, d_idx]
                if iou_val >= self.iou_threshold:
                    self.trackers[t_idx].update(det_bboxes[d_idx])
                    matched_det_indices.add(d_idx)
            
            # Step 4: Create new trackers for unmatched detections
            for d_idx, det_bbox in enumerate(det_bboxes):
                if d_idx not in matched_det_indices:
                    new_tracker = PinholeKalmanTracker(
                        self.focal_length,
                        self.real_height,
                        self.dt
                    )
                    new_tracker.initialize(det_bbox, self.next_id)
                    self.next_id += 1
                    self.trackers.append(new_tracker)
        else:
            # No existing trackers - create for all detections
            for det_bbox in det_bboxes:
                new_tracker = PinholeKalmanTracker(
                    self.focal_length,
                    self.real_height,
                    self.dt
                )
                new_tracker.initialize(det_bbox, self.next_id)
                self.next_id += 1
                self.trackers.append(new_tracker)
        
        # Step 5: Remove dead trackers
        self.trackers = [t for t in self.trackers 
                        if t.time_since_update < self.max_age]
        
        # Return confirmed tracks only
        return [t.get_state() for t in self.trackers 
               if t.hits >= self.min_hits]
    
    def get_all_tracks(self):
        """Get all tracks including unconfirmed ones."""
        return [t.get_state() for t in self.trackers]


# =============================================================================
# EXTENDED KALMAN FILTER VARIANT (Optional - for better accuracy)
# =============================================================================

class ExtendedPinholeKalmanTracker:
    """
    Extended Kalman Filter variant that properly handles the non-linearity
    of the pinhole measurement model.
    
    Instead of linearizing around the reference point, EKF linearizes around
    the current state estimate using the Jacobian of the measurement function.
    
    Measurement Model (non-linear):
        z = h(x) = f * H_real / Z
        
    Jacobian:
        H_jacobian = dh/dZ = -f * H_real / Z^2
    
    This provides more accurate estimation especially at varying depths.
    """
    
    def __init__(self, focal_length, real_height=1.5, dt=0.1):
        """Initialize EKF tracker."""
        self.f = focal_length
        self.H_real = real_height
        self.dt = dt
        
        # State dimension: [Z, Vz, y, Vy, x, Vx]
        self.dim_x = 6
        # Measurement dimension: [h_bbox, y_center, x_center]
        self.dim_z = 3
        
        # State vector
        self.x = np.zeros((self.dim_x, 1))
        
        # State covariance
        self.P = np.eye(self.dim_x) * 100
        
        # Process noise
        self.Q = np.diag([0.1, 0.5, 0.1, 0.5, 0.1, 0.5])
        
        # Measurement noise (base)
        self.R = np.diag([2.0, 5.0, 5.0])
        
        # State transition matrix
        self.F = np.array([
            [1, dt, 0, 0,  0, 0 ],
            [0, 1,  0, 0,  0, 0 ],
            [0, 0,  1, dt, 0, 0 ],
            [0, 0,  0, 1,  0, 0 ],
            [0, 0,  0, 0,  1, dt],
            [0, 0,  0, 0,  0, 1 ]
        ])
        
        self.initialized = False
        self.track_id = None
        self.age = 0
        self.hits = 0
        self.time_since_update = 0
        
    def h(self, x):
        """
        Non-linear measurement function.
        Converts state to expected measurement.
        
        h(x) = [f * H_real / Z, y, x]
        """
        Z = max(x[0, 0], 1.0)  # Prevent division by zero
        h_bbox = (self.f * self.H_real) / Z
        return np.array([[h_bbox], [x[2, 0]], [x[4, 0]]])
    
    def H_jacobian(self, x):
        """
        Jacobian of measurement function w.r.t. state.
        
        dh/dx = [
            [-f*H/Z^2, 0, 0, 0, 0, 0],  # dh_bbox/d(state)
            [0, 0, 1, 0, 0, 0],          # dy/d(state)
            [0, 0, 0, 0, 1, 0]           # dx/d(state)
        ]
        """
        Z = max(x[0, 0], 1.0)
        dh_dZ = -(self.f * self.H_real) / (Z ** 2)
        
        H = np.zeros((self.dim_z, self.dim_x))
        H[0, 0] = dh_dZ  # Partial of h_bbox w.r.t. Z
        H[1, 2] = 1.0    # Partial of y w.r.t. y
        H[2, 4] = 1.0    # Partial of x w.r.t. x
        
        return H
    
    def predict(self):
        """EKF prediction step."""
        # State prediction
        self.x = self.F @ self.x
        
        # Covariance prediction
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        self.age += 1
        self.time_since_update += 1
        
        return self.x.flatten()
    
    def update(self, z_meas):
        """
        EKF update step with measurement.
        
        Args:
            z_meas: [h_bbox, y_center, x_center] measurement vector
        """
        z = np.array(z_meas).reshape(-1, 1)
        
        # Linearize around current state
        H = self.H_jacobian(self.x)
        
        # Innovation (measurement residual)
        y = z - self.h(self.x)
        
        # Innovation covariance
        S = H @ self.P @ H.T + self.R
        
        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # State update
        self.x = self.x + K @ y
        
        # Covariance update (Joseph form for numerical stability)
        I = np.eye(self.dim_x)
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ self.R @ K.T
        
        self.hits += 1
        self.time_since_update = 0


if __name__ == '__main__':
    # Simple test
    print("Testing PinholeKalmanTracker...")
    
    # KITTI-like focal length
    focal_length = 721.5377  # pixels
    
    tracker = PinholeKalmanTracker(focal_length, real_height=1.5, dt=0.1)
    
    # Simulate a bounding box at ~30m
    # h = f * H_real / Z => h = 721.5 * 1.5 / 30 = 36.1 pixels
    bbox = [600, 200, 660, 236]  # 60x36 bbox
    
    tracker.initialize(bbox, track_id=1)
    state = tracker.get_state()
    print(f"Initial state: Z={state['Z']:.2f}m")
    
    # Simulate approaching (bbox gets larger)
    for i in range(10):
        h_new = 36 + i * 2  # Growing bbox height
        bbox_new = [600, 200, 660, 200 + h_new]
        tracker.predict()
        tracker.update(bbox_new)
        state = tracker.get_state()
        print(f"Frame {i+1}: Z={state['Z']:.2f}m, Vz={state['Vz']:.2f}m/s")
    
    print("\nTest complete!")
