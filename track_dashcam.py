import cv2
import os
import numpy as np
from ultralytics import YOLO

VIDEO_PATH = "dashcam.mp4"
FOCAL_LENGTH = 1300
VEHICLE_HEIGHTS = {2: 1.52, 5: 2.20, 7: 2.80}
Z_ref = 25.0

START_SECOND = 12
END_SECOND = 25
FPS = 30
START_FRAME = START_SECOND * FPS
END_FRAME = END_SECOND * FPS

EGO_SPEED_KMH = 50
EGO_SPEED_MS = EGO_SPEED_KMH / 3.6

DANGER_DIST = 12
CAUTION_DIST = 30

# Max reasonable relative velocity (m/s)
# Two cars at 100 km/h towards each other = ~56 m/s relative
MAX_VELOCITY = 40

def get_safety_color(depth, velocity, box_cx, frame_width):
    frame_center = frame_width / 2
    lateral_offset = abs(box_cx - frame_center) / frame_center
    lateral_factor = 1.0 - (lateral_offset * 0.4)
    velocity_adjustment = velocity * 0.3
    effective_depth = (depth + velocity_adjustment) / lateral_factor
    
    if effective_depth < DANGER_DIST:
        return (0, 0, 255)
    elif effective_depth < CAUTION_DIST:
        return (0, 180, 255)
    else:
        return (0, 255, 0)

cap = cv2.VideoCapture(VIDEO_PATH)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

print(f"Video: {width}x{height} @ {fps:.1f}fps")
print(f"Processing: {START_SECOND}s to {END_SECOND}s")

cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)

os.makedirs('outputs/dashcam_frames', exist_ok=True)
for f in os.listdir('outputs/dashcam_frames'):
    os.remove(f'outputs/dashcam_frames/{f}')

detector = YOLO('yolov8n.pt')

class KalmanTracker:
    def __init__(self, z, cy, cx, dt):
        self.x = np.array([[z], [0.], [cy], [0.], [cx], [0.]])
        self.F = np.array([[1,dt,0,0,0,0],[0,1,0,0,0,0],[0,0,1,dt,0,0],[0,0,0,1,0,0],[0,0,0,0,1,dt],[0,0,0,0,0,1.]])
        self.H = np.array([[1,0,0,0,0,0],[0,0,1,0,0,0],[0,0,0,0,1,0.]])
        self.P = np.diag([4.,5.,100.,50.,100.,50.])
        # Increased process noise for smoother velocity
        self.Q = np.diag([0.5, 1.0, 5., 10., 5., 10.])
        # Higher measurement noise to trust model more
        self.R = np.diag([3., 30., 30.])
        self.dt = dt
    
    def predict(self):
        self.x = self.F @ self.x
        self.P = 1.005 * (self.F @ self.P @ self.F.T) + self.Q
        # Regularize velocity - decay towards zero
        self.x[1,0] *= 0.95  # Vz decay
        self.x[3,0] *= 0.95  # Vy decay
        self.x[5,0] *= 0.95  # Vx decay
    
    def update(self, z_meas):
        z = np.array(z_meas).reshape(-1,1)
        scale = max(0.5, (float(self.x[0,0])/Z_ref)**2)
        R = self.R.copy()
        R[0,0] *= scale
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
        
        # Clamp velocity to reasonable range
        self.x[1,0] = np.clip(self.x[1,0], -MAX_VELOCITY, MAX_VELOCITY)
        self.x[3,0] = np.clip(self.x[3,0], -200, 200)
        self.x[5,0] = np.clip(self.x[5,0], -200, 200)

dt = 1.0 / fps
tracks = {}
next_id = 1
frame_idx = 0
output_idx = 0
last_detection_frame = 0

while True:
    ret, frame = cap.read()
    current_frame = START_FRAME + frame_idx
    
    if not ret or current_frame >= END_FRAME:
        break
    
    results = detector(frame, verbose=False, classes=[2, 5, 7])
    
    dets = []
    for r in results:
        for box in r.boxes:
            x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            if conf > 0.3:
                h = y2-y1
                cx,cy = (x1+x2)/2, (y1+y2)/2
                H_real = VEHICLE_HEIGHTS.get(cls, 1.52)
                z = (FOCAL_LENGTH * H_real) / h if h > 0 else 50
                dets.append({'box':[x1,y1,x2,y2], 'cx':cx, 'cy':cy, 'z':z})
    
    for t in tracks.values():
        t['kf'].predict()
    
    used_t, used_d, matches = set(), set(), []
    for di, d in enumerate(dets):
        best_tid, best_dist = None, 100
        for tid, t in tracks.items():
            if tid not in used_t:
                dist = abs(d['cx'] - t['cx'])
                if dist < best_dist:
                    best_dist, best_tid = dist, tid
        if best_tid:
            matches.append((di, best_tid))
            used_t.add(best_tid)
            used_d.add(di)
    
    for di, tid in matches:
        d = dets[di]
        tracks[tid]['kf'].update([d['z'], d['cy'], d['cx']])
        tracks[tid]['box'], tracks[tid]['cx'], tracks[tid]['age'] = d['box'], d['cx'], 0
    
    for di, d in enumerate(dets):
        if di not in used_d:
            tracks[next_id] = {'kf': KalmanTracker(d['z'], d['cy'], d['cx'], dt), 'box': d['box'], 'cx': d['cx'], 'age': 0}
            next_id += 1
    
    for tid in [t for t,v in tracks.items() if t not in used_t and v['age'] > 10]:
        del tracks[tid]
    for t in tracks:
        if t not in used_t:
            tracks[t]['age'] += 1
    
    active_tracks = sum(1 for t in tracks.values() if t['age'] == 0)
    if active_tracks > 0:
        last_detection_frame = output_idx
    
    for tid, t in tracks.items():
        if t['age'] == 0:
            x1,y1,x2,y2 = map(int, t['box'])
            z = float(t['kf'].x[0,0])
            v = float(t['kf'].x[1,0])
            box_cx = (x1 + x2) / 2
            
            color = get_safety_color(z, v, box_cx, width)
            
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 3)
            label = f"ID:{tid} Z:{z:.1f}m V:{v:.1f}m/s"
            cv2.rectangle(frame, (x1, y1-22), (x1+len(label)*9, y1), color, -1)
            cv2.putText(frame, label, (x1+2, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
    
    cv2.imwrite(f'outputs/dashcam_frames/frame_{output_idx:05d}.png', frame)
    
    if frame_idx % 50 == 0:
        print(f"Frame {frame_idx}/{END_FRAME-START_FRAME} | Active: {active_tracks}")
    
    frame_idx += 1
    output_idx += 1

cap.release()

final_frame = min(last_detection_frame + 30, output_idx)
print(f"\nTrimming to frame {final_frame}")

for i in range(final_frame, output_idx):
    path = f'outputs/dashcam_frames/frame_{i:05d}.png'
    if os.path.exists(path):
        os.remove(path)

print(f"Creating video...")
os.system(f'ffmpeg -y -framerate {fps} -i outputs/dashcam_frames/frame_%05d.png -c:v libx264 -pix_fmt yuv420p outputs/dashcam_tracked.mp4')
print("Done! outputs/dashcam_tracked.mp4")
