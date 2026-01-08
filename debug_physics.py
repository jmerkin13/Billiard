
import cv2
import numpy as np
import mss
import time
import traceback
import json
import os
import sys
import argparse
from collections import namedtuple
import math
from datetime import datetime
from pynput import keyboard

# --- Configuration ---
MONITOR = {"top": 75, "left": 2151, "width": 1380, "height": 750}
WINDOW_NAME = "Pool Physics Debug"
CONFIG_FILE = None
TARGET_FPS = 45
FRAME_TIME = 1.0 / TARGET_FPS

# --- Physics Constants (Felt Friction) ---
# Scale: 1380px width / ~2.54m playable surface approx = ~543 px/meter
# Adjust PIXELS_PER_METER to match your specific table coordinates
PIXELS_PER_METER = 543.0 
GRAVITY = 9.81 * PIXELS_PER_METER

# Friction Coefficients
MU_ROLL = 0.015     # Standard rolling resistance
MU_SLIDE = 0.2      # Sliding friction (initial skid)
MU_NAP = 0.005      # Extra drag when moving against the cloth nap

# --- Ball and Bounce Settings ---
BALL_RADIUS = 18
MAX_BOUNCES = 2
POCKET_THRESHOLD = 9

# --- HSV Color Ranges ---
LOWER_PINK = np.array([147, 215, 0])
UPPER_PINK = np.array([180, 255, 255])
LOWER_WHITE = np.array([0, 35, 184])
UPPER_WHITE = np.array([132, 124, 255])
LOWER_PURPLE = np.array([132, 232, 154])
UPPER_PURPLE = np.array([180, 255, 174])
LOWER_RED1 = np.array([0, 150, 100])
UPPER_RED1 = np.array([10, 255, 255])
LOWER_RED2 = np.array([170, 150, 100])
UPPER_RED2 = np.array([180, 255, 255])
LOWER_BLUE = np.array([100, 150, 100])
UPPER_BLUE = np.array([130, 255, 255])

# Rail proximity threshold
RAIL_PROXIMITY = 30 

# --- Detection Parameters ---
ROI_RADIUS = 70
MIN_PIXELS = 20

# --- Named Tuples ---
Rail = namedtuple('Rail', ['start', 'end'])
BounceRail = namedtuple('BounceRail', ['start', 'end', 'normal'])
BounceInfo = namedtuple('BounceInfo', ['point', 'incident_angle', 'rail_idx'])

# --- Global Rail Storage ---
RAILS_LIST = []
BOUNCE_RAILS = []
NON_BOUNCE_RAILS = []
POCKET_ENDPOINTS = []

RAIL_NAMES = ["top_left", "top_right", "bottom_left", "bottom_right", "left", "right"]


# ---------------- Physics Engine (New) ---------------- #

def apply_cloth_friction(vel_x, vel_y, dt):
    """
    Applies linear deceleration based on cloth friction.
    Returns (new_vel_x, new_vel_y).
    """
    speed = math.hypot(vel_x, vel_y)
    
    # 1. Stop if too slow (prevents jitter)
    if speed < 2.0: # 2 pixels/sec threshold
        return 0.0, 0.0

    # 2. Determine Friction Coefficient
    current_mu = MU_ROLL
    
    # Nap Check: If moving UP the table (negative Y), add drag
    if vel_y < 0:
        current_mu += MU_NAP

    # 3. Calculate Deceleration (Linear, not Exponential)
    # Force = mass * a -> a = mu * g
    deceleration = current_mu * GRAVITY * dt

    # 4. Apply Braking
    new_speed = speed - deceleration

    if new_speed < 0:
        new_speed = 0

    # 5. Re-apply direction
    scale_factor = new_speed / speed
    return vel_x * scale_factor, vel_y * scale_factor


# ---------------- Configuration Loader ---------------- #

def load_rail_config():
    global RAILS_LIST, BOUNCE_RAILS, NON_BOUNCE_RAILS, POCKET_ENDPOINTS

    if CONFIG_FILE is None:
        print("[ERROR] No config file specified.")
        return False

    if not os.path.exists(CONFIG_FILE):
        print(f"[ERROR] Config file not found: {CONFIG_FILE}")
        return False

    try:
        with open(CONFIG_FILE, 'r') as f:
            data = json.load(f)

        RAILS_LIST.clear()
        BOUNCE_RAILS.clear()
        NON_BOUNCE_RAILS.clear()
        POCKET_ENDPOINTS.clear()

        def get_pts(item):
            return ((item["start_x"], item["start_y"]), (item["end_x"], item["end_y"]))

        EDGE_NORMALS = {
            "top": (0, 1),
            "bottom": (0, -1),
            "left": (1, 0),
            "right": (-1, 0)
        }

        standard_keys = ["top_left", "top_right", "bottom_left", "bottom_right", "left_vertical", "right_vertical"]

        for key in standard_keys:
            if key not in data:
                continue
            pts = get_pts(data[key])
            start, end = pts
            RAILS_LIST.append(Rail(start=start, end=end))

            for edge, normal in EDGE_NORMALS.items():
                if key.startswith(edge):
                    nx, ny = normal
                    # Physically offset the bounce rail by ball radius
                    phy_start = (start[0] + nx * BALL_RADIUS, start[1] + ny * BALL_RADIUS)
                    phy_end = (end[0] + nx * BALL_RADIUS, end[1] + ny * BALL_RADIUS)
                    BOUNCE_RAILS.append(BounceRail(start=phy_start, end=phy_end, normal=normal))
                    break

        for key, value in data.items():
            if key.startswith("pocket_"):
                pts = get_pts(value)
                NON_BOUNCE_RAILS.append(Rail(start=pts[0], end=pts[1]))

        all_endpoints = set()
        for rail in RAILS_LIST:
            all_endpoints.add(rail.start)
            all_endpoints.add(rail.end)
        for pocket in NON_BOUNCE_RAILS:
            all_endpoints.add(pocket.start)
            all_endpoints.add(pocket.end)
        POCKET_ENDPOINTS.extend(all_endpoints)

        print(f"[CONFIG] Loaded: {os.path.abspath(CONFIG_FILE)}")
        return True

    except Exception as e:
        print(f"[ERROR] Config load failed: {e}")
        return False


# ---------------- Detection ---------------- #

def detect_ghostball(hsv_image, mask_pink):
    cv2.inRange(hsv_image, LOWER_PINK, UPPER_PINK, dst=mask_pink)
    contours, _ = cv2.findContours(mask_pink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
    c = max(contours, key=cv2.contourArea)
    M = cv2.moments(c)
    if M["m00"] == 0: return None
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

def detect_cueball(hsv_image, mask_purple, ghostball_center=None):
    cv2.inRange(hsv_image, LOWER_PURPLE, UPPER_PURPLE, dst=mask_purple)
    if ghostball_center:
        cv2.circle(mask_purple, ghostball_center, BALL_RADIUS + 10, 0, -1)
    contours, _ = cv2.findContours(mask_purple, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
    c = max(contours, key=cv2.contourArea)
    M = cv2.moments(c)
    if M["m00"] == 0: return None
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

def detect_all_object_balls(hsv_image, mask_red1, mask_red2, mask_blue):
    all_balls = []
    # Red
    cv2.inRange(hsv_image, LOWER_RED1, UPPER_RED1, dst=mask_red1)
    cv2.inRange(hsv_image, LOWER_RED2, UPPER_RED2, dst=mask_red2)
    cv2.bitwise_or(mask_red1, mask_red2, dst=mask_red1)
    contours, _ = cv2.findContours(mask_red1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if 300 < cv2.contourArea(c) < 2000:
            M = cv2.moments(c)
            if M["m00"] > 0:
                all_balls.append(((int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])), 'red'))
    # Blue
    cv2.inRange(hsv_image, LOWER_BLUE, UPPER_BLUE, dst=mask_blue)
    contours, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if 300 < cv2.contourArea(c) < 2000:
            M = cv2.moments(c)
            if M["m00"] > 0:
                all_balls.append(((int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])), 'blue'))
    return all_balls

def get_circular_roi(image, center, radius, roi_buffer, mask_circle):
    cx, cy = center
    h, w = image.shape[:2]
    x0, y0 = max(0, cx - radius), max(0, cy - radius)
    x1, y1 = min(w, cx + radius), min(h, cy + radius)
    rw, rh = x1 - x0, y1 - y0
    if rw <= 0 or rh <= 0: return None, None

    roi = roi_buffer[:rh, :rw]
    mask = mask_circle[:rh, :rw]
    roi[:] = image[y0:y1, x0:x1]
    mask[:] = 0
    cv2.circle(mask, (cx - x0, cy - y0), radius, 255, -1)
    cv2.bitwise_and(roi, roi, dst=roi, mask=mask)
    return roi, (x0, y0, rw, rh)

def detect_aim_direction_fitline(image_roi, roi_rect, ghostball_center, hsv_roi, mask_white):
    h, w = image_roi.shape[:2]
    hsv = hsv_roi[:h, :w]
    mask = mask_white[:h, :w]
    cv2.cvtColor(image_roi, cv2.COLOR_BGR2HSV, dst=hsv)
    cv2.inRange(hsv, LOWER_WHITE, UPPER_WHITE, dst=mask)
    points = cv2.findNonZero(mask)
    if points is None or len(points) < MIN_PIXELS: return None
    
    points = points.reshape(-1, 2).astype(np.float32)
    line = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy = line[0][0], line[1][0]
    
    x_roi, y_roi, _, _ = roi_rect
    mean = points.mean(axis=0)
    to_mean = ((mean[0] + x_roi) - ghostball_center[0], (mean[1] + y_roi) - ghostball_center[1])
    
    if vx * to_mean[0] + vy * to_mean[1] < 0:
        vx, vy = -vx, -vy
    
    mag = np.hypot(vx, vy)
    return None if mag == 0 else (vx / mag, vy / mag)


# ---------------- Geometry ---------------- #

def get_distance_sq_to_segment(point, start, end):
    px, py = point
    x1, y1 = start
    x2, y2 = end
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0: return (px - x1)**2 + (py - y1)**2
    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx*dx + dy*dy)))
    return (px - (x1 + t * dx))**2 + (py - (y1 + t * dy))**2

def reflect_vector(dx, dy, normal):
    nx, ny = normal
    dot = dx * nx + dy * ny
    return (dx - 2 * dot * nx, dy - 2 * dot * ny)

def ray_segment_intersection(origin, direction, s0, s1):
    ox, oy = origin
    dx, dy = direction
    x1, y1 = s0
    x2, y2 = s1
    sx, sy = x2 - x1, y2 - y1
    denom = dx * sy - dy * sx
    if abs(denom) < 1e-9: return None
    t = ((x1 - ox) * sy - (y1 - oy) * sx) / denom
    u = ((x1 - ox) * dy - (y1 - oy) * dx) / denom
    if t > 1e-6 and 0 <= u <= 1: return (ox + dx * t, oy + dy * t, t)
    return None

def ray_circle_intersection(origin, direction, center, radius):
    ox, oy = origin
    dx, dy = direction
    cx, cy = center
    fx, fy = ox - cx, oy - cy
    a = dx * dx + dy * dy
    b = 2 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius
    disc = b * b - 4 * a * c
    if disc < 0: return None
    sqrt_disc = np.sqrt(disc)
    t1, t2 = (-b - sqrt_disc) / (2 * a), (-b + sqrt_disc) / (2 * a)
    if t1 > 1e-6: return t1
    if t2 > 1e-6: return t2
    return None

def calculate_incident_angle(dir_vec, rail_idx):
    rail = BOUNCE_RAILS[rail_idx]
    normal = rail.normal
    inc_x, inc_y = -dir_vec[0], -dir_vec[1]
    dot_normal = abs(inc_x * normal[0] + inc_y * normal[1])
    # Clamp value to domain [-1, 1] for acos
    return 90.0 - math.degrees(math.acos(max(-1.0, min(1.0, dot_normal))))

def calculate_aim_path(start, direction):
    # This remains Geometric (Idealized) for the aim line drawing
    segments = []
    bounces = []
    pos = start
    dir_vec = direction
    last_rail = -1

    for bounce in range(MAX_BOUNCES + 1):
        hit, rail_idx, best_t, hit_type = None, -1, float("inf"), "none"

        # Check Pockets
        for pt in POCKET_ENDPOINTS:
            t = ray_circle_intersection(pos, dir_vec, pt, POCKET_THRESHOLD)
            if t and t < best_t:
                hit, best_t, hit_type = (pos[0] + dir_vec[0] * t, pos[1] + dir_vec[1] * t, t), t, "pocket_zone"

        if not hit:
            # Check Rails
            for i, rail in enumerate(BOUNCE_RAILS):
                if i == last_rail: continue
                r = ray_segment_intersection(pos, dir_vec, rail.start, rail.end)
                if r and r[2] < best_t:
                    hit, rail_idx, best_t, hit_type = r, i, r[2], "bounce"

            # Check Pocket Lines
            for pocket in NON_BOUNCE_RAILS:
                r = ray_segment_intersection(pos, dir_vec, pocket.start, pocket.end)
                if r and r[2] < best_t:
                    hit, best_t, hit_type = r, r[2], "pocket"

        if hit is None:
            segments.append((pos, (pos[0] + dir_vec[0] * 3000, pos[1] + dir_vec[1] * 3000)))
            break

        hit_point = (hit[0], hit[1])
        segments.append((pos, hit_point))

        if hit_type in ["pocket", "pocket_zone"]:
            segments.append((hit_point, (hit_point[0] + dir_vec[0] * 30, hit_point[1] + dir_vec[1] * 30)))
            break
        else:
            inc_angle = calculate_incident_angle(dir_vec, rail_idx)
            bounces.append(BounceInfo(point=hit_point, incident_angle=inc_angle, rail_idx=rail_idx))
            if bounce < MAX_BOUNCES:
                dir_vec = reflect_vector(dir_vec[0], dir_vec[1], BOUNCE_RAILS[rail_idx].normal)
                pos = (hit_point[0] + dir_vec[0] * 0.5, hit_point[1] + dir_vec[1] * 0.5)
                last_rail = rail_idx
            else:
                break
    return segments, bounces


# ---------------- Drawing ---------------- #

def draw_debug_overlay(frame, out, ghostball_center, cueball_center, direction, aim_data, bounces, state, all_balls=None):
    np.copyto(out, frame)
    h, w = out.shape[:2]

    if state['show_rails']:
        for r in RAILS_LIST: cv2.line(out, r.start, r.end, (0, 0, 0), 1)
        for p in NON_BOUNCE_RAILS: cv2.line(out, p.start, p.end, (255, 255, 0), 1)

    if state['show_all_balls'] and all_balls:
        for i, (center, color) in enumerate(all_balls):
            col = (0, 0, 255) if color == 'red' else (255, 0, 0)
            cv2.circle(out, center, BALL_RADIUS, col, 1)
            cv2.putText(out, f"{color[0].upper()}{i+1}", (center[0]+12, center[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

    if aim_data:
        segments, _ = aim_data
        for s, e in segments: cv2.line(out, (int(s[0]), int(s[1])), (int(e[0]), int(e[1])), (0, 0, 0), 1)
        for b in bounces:
            cv2.circle(out, (int(b.point[0]), int(b.point[1])), BALL_RADIUS, (0, 165, 255), 1)

    if ghostball_center: cv2.circle(out, ghostball_center, BALL_RADIUS, (0, 255, 0), 1)
    if cueball_center and state['aim_mode'] == 1: cv2.circle(out, cueball_center, BALL_RADIUS, (255, 0, 255), 1)

    # Info Panels
    lines = [
        f"MODE: {'VIDEO' if state['video_mode'] else 'LIVE'} | FPS: {state['fps']:.1f}",
        f"Frame: {state['frame_num']} | Time: {state['video_time']:.2f}s",
        f"Aim: {'CUE LINE' if state['aim_mode'] else 'WHITE LINE'} | Track: {'ON' if state['tracking'] else 'OFF'}"
    ]
    for i, l in enumerate(lines): cv2.putText(out, l, (10, 22 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # Status Bar
    bar = "Q:Quit SPACE:Pause R:Rails P:PosLog A:AngleLog S:Save M:Mode T:Track B:Balls"
    cv2.putText(out, bar, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)


# ---------------- Logging ---------------- #

def log_position(ghostball_center, cueball_center, direction, frame_num, timestamp, aim_mode):
    if ghostball_center:
        d_str = f"({direction[0]:.4f}, {direction[1]:.4f})" if direction else "None"
        print(f"[POS] Frame {frame_num:6d} | t={timestamp:8.3f}s | GB={ghostball_center} | Dir={d_str}")

def log_angles(bounces, frame_num, timestamp):
    if bounces:
        for i, b in enumerate(bounces):
            r_name = RAIL_NAMES[b.rail_idx] if b.rail_idx < len(RAIL_NAMES) else f"rail_{b.rail_idx}"
            print(f"[PRED] Frame {frame_num:6d} | t={timestamp:8.3f}s | Bounce {i+1}: {r_name} | In={b.incident_angle:.1f}°")


# ---------------- Main ---------------- #

def main():
    global CONFIG_FILE
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?", help="Video file path")
    parser.add_argument("--start", type=float, default=0, help="Start time (s)")
    parser.add_argument("--config", "-c", type=str, default="rail_calibration.json")
    args = parser.parse_args()

    CONFIG_FILE = args.config
    if not load_rail_config(): return

    state = {
        'running': True, 'paused': False, 'show_rails': True, 'log_position': False, 'log_angles': False,
        'fps': 0.0, 'video_mode': args.video is not None, 'frame_num': 0, 'total_frames': 0, 'video_time': 0.0,
        'aim_mode': 0, 'prev_gb': None, 'last_logged_gb': None, 'last_gb_pos': None,
        'tracking': False, 'track_bounces': [], 'prev_track_balls': [], 'ball_tracks': {}, 
        'show_all_balls': False
    }

    cap = None
    sct = None
    
    if state['video_mode']:
        cap = cv2.VideoCapture(args.video)
        state['total_frames'] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if args.start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * cap.get(cv2.CAP_PROP_FPS)))
    else:
        sct = mss.mss()

    frame = np.zeros((750, 1380, 3), np.uint8)
    hsv_frame = np.zeros_like(frame)
    out = np.zeros_like(frame)
    
    # Pre-allocate masks
    mask_pink = np.zeros(frame.shape[:2], np.uint8)
    mask_purple = np.zeros(frame.shape[:2], np.uint8)
    mask_obj = np.zeros(frame.shape[:2], np.uint8)
    mask_red1 = np.zeros(frame.shape[:2], np.uint8)
    mask_red2 = np.zeros(frame.shape[:2], np.uint8)
    mask_blue = np.zeros(frame.shape[:2], np.uint8)
    
    roi_size = ROI_RADIUS * 2
    roi_buffer = np.zeros((roi_size, roi_size, 3), np.uint8)
    hsv_roi = np.zeros((roi_size, roi_size, 3), np.uint8)
    mask_white = np.zeros((roi_size, roi_size), np.uint8)
    mask_circle = np.zeros((roi_size, roi_size), np.uint8)

    actions = {'save': False, 'step_f': False, 'step_b': False}

    def on_key_press(key):
        try:
            if hasattr(key, 'char') and key.char:
                c = key.char.lower()
                if c == 'q': state['running'] = False
                elif c == 'r': state['show_rails'] = not state['show_rails']
                elif c == 'p': state['log_position'] = not state['log_position']
                elif c == 'a': state['log_angles'] = not state['log_angles']
                elif c == 's': actions['save'] = True
                elif c == 'l': load_rail_config()
                elif c == 'c': os.system('clear' if os.name != 'nt' else 'cls')
                elif c == 'm': state['aim_mode'] = 1 - state['aim_mode']
                elif c == 't': 
                    state['tracking'] = not state['tracking']
                    if state['tracking']: print("[TRACK] STARTED")
                    else: print("[TRACK] STOPPED")
                    state['ball_tracks'] = {} # Reset tracks
                elif c == 'b': state['show_all_balls'] = not state['show_all_balls']
                elif c == '.': actions['step_f'] = True
                elif c == ',': actions['step_b'] = True
            elif key == keyboard.Key.space: state['paused'] = not state['paused']
        except: pass

    listener = keyboard.Listener(on_press=on_key_press)
    listener.start()

    fps_timer = time.perf_counter()
    frame_count = 0

    try:
        while state['running']:
            start_t = time.perf_counter()
            
            if actions['save']:
                cv2.imwrite(f"debug_{datetime.now().strftime('%H%M%S')}.png", out)
                actions['save'] = False
            
            # Frame Capture
            if state['video_mode']:
                if not state['paused'] or actions['step_f'] or actions['step_b']:
                    if actions['step_b']: cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, state['frame_num']-2))
                    actions['step_f'], actions['step_b'] = False, False
                    
                    ret, raw = cap.read()
                    if not ret: state['paused'] = True; continue
                    if raw.shape[:2] != (750, 1380): raw = cv2.resize(raw, (1380, 750))
                    frame[:] = raw
                    state['frame_num'] = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    state['video_time'] = state['frame_num'] / cap.get(cv2.CAP_PROP_FPS)
            else:
                frame[:] = np.asarray(sct.grab(MONITOR))[:, :, :3]
                state['frame_num'] += 1
                state['video_time'] = time.perf_counter()

            cv2.cvtColor(frame, cv2.COLOR_BGR2HSV, dst=hsv_frame)

            # Detection
            gb = detect_ghostball(hsv_frame, mask_pink)
            cb = None
            direction = None
            aim_data = None
            bounces = []
            all_balls = []

            if state['show_all_balls'] or state['tracking']:
                all_balls = detect_all_object_balls(hsv_frame, mask_red1, mask_red2, mask_blue)

            if gb:
                state['last_gb_pos'] = gb
                if state['prev_gb']:
                    if math.hypot(gb[0]-state['prev_gb'][0], gb[1]-state['prev_gb'][1]) < 3:
                        # Stationary - Calculate Aim
                        if state['aim_mode'] == 0:
                            roi, rect = get_circular_roi(frame, gb, ROI_RADIUS, roi_buffer, mask_circle)
                            if roi is not None:
                                direction = detect_aim_direction_fitline(roi, rect, gb, hsv_roi, mask_white)
                        elif state['aim_mode'] == 1:
                            cb = detect_cueball(hsv_frame, mask_purple, gb)
                            if cb:
                                dx, dy = gb[0]-cb[0], gb[1]-cb[1]
                                mag = math.hypot(dx, dy)
                                if mag > 0: direction = (dx/mag, dy/mag)
                        
                        if direction:
                            start_pt = (float(cb[0]), float(cb[1])) if (state['aim_mode']==1 and cb) else (float(gb[0]), float(gb[1]))
                            aim_data = calculate_aim_path(start_pt, direction)
                            bounces = aim_data[1]

                        # Log
                        if state['log_position'] and state['last_logged_gb'] != gb:
                            log_position(gb, cb, direction, state['frame_num'], state['video_time'], state['aim_mode'])
                            if state['log_angles']: log_angles(bounces, state['frame_num'], state['video_time'])
                            state['last_logged_gb'] = gb
                state['prev_gb'] = gb

            # --- IMPROVED TRACKING LOGIC (Vector Based) ---
            if state['tracking'] and all_balls and state['prev_track_balls']:
                for (pos, color) in all_balls:
                    # Match with previous frame
                    best_prev, min_dist = None, float('inf')
                    for (p_pos, p_col) in state['prev_track_balls']:
                        if p_col == color:
                            d = math.hypot(pos[0]-p_pos[0], pos[1]-p_pos[1])
                            if d < min_dist: min_dist, best_prev = d, p_pos
                    
                    if best_prev and 5 < min_dist < 100:
                        # Calculated Actual Velocity Vector
                        vx, vy = pos[0]-best_prev[0], pos[1]-best_prev[1]
                        
                        # --- PHYSICS FRICTION APPLICATION EXAMPLE ---
                        # If we wanted to simulate the next step using our new engine:
                        # pred_vx, pred_vy = apply_cloth_friction(vx, vy, 1.0/60.0)
                        # --------------------------------------------

                        # Check Rails with Velocity Logic
                        for i, rail in enumerate(BOUNCE_RAILS):
                            dist = math.sqrt(get_distance_sq_to_segment(pos, rail.start, rail.end))
                            
                            if dist < RAIL_PROXIMITY:
                                # Get Rail Normal
                                nx, ny = rail.normal
                                # Dot Product: If < 0, ball is moving INTO the wall. If > 0, moving AWAY.
                                dot_prod = vx * nx + vy * ny
                                
                                track_key = f"{color}_{i}" # Unique key per ball/rail combo
                                
                                # Only register if moving INTO wall and not recently triggered
                                if dot_prod < -0.5: 
                                    if track_key not in state['ball_tracks'] or (state['frame_num'] - state['ball_tracks'][track_key] > 10):
                                        mag = math.hypot(vx, vy)
                                        in_angle = calculate_incident_angle((vx/mag, vy/mag), i)
                                        r_name = RAIL_NAMES[i] if i < len(RAIL_NAMES) else str(i)
                                        print(f"[ACTUAL] Frame {state['frame_num']} | {color.upper()} hit {r_name} | In={in_angle:.1f}°")
                                        state['ball_tracks'][track_key] = state['frame_num']

            state['prev_track_balls'] = all_balls

            draw_debug_overlay(frame, out, gb, cb, direction, aim_data, bounces, state, all_balls)
            cv2.imshow(WINDOW_NAME, out)
            cv2.waitKey(1)

            frame_count += 1
            if time.perf_counter() - fps_timer >= 0.5:
                state['fps'] = frame_count / (time.perf_counter() - fps_timer)
                frame_count = 0
                fps_timer = time.perf_counter()

    except KeyboardInterrupt: pass
    finally:
        listener.stop()
        if cap: cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
