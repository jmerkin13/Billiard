import cv2
import numpy as np
import math
import json
import os
from collections import namedtuple

# --- Named Tuples ---
Rail = namedtuple('Rail', ['start', 'end'])
BounceRail = namedtuple('BounceRail', ['start', 'end', 'normal'])
BounceInfo = namedtuple('BounceInfo', ['point', 'incident_angle', 'rail_idx'])

# --- Physics Constants (Defaults) ---
BALL_RADIUS = 18
GRAVITY = 9.81 * 543.0 # derived from PIXELS_PER_METER = 543.0
MU_ROLL = 0.015
MU_SLIDE = 0.2
MU_NAP = 0.005

# --- Geometry Functions ---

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

def calculate_incident_angle(dir_vec, normal):
    inc_x, inc_y = -dir_vec[0], -dir_vec[1]
    dot_normal = abs(inc_x * normal[0] + inc_y * normal[1])
    # Clamp value to domain [-1, 1] for acos
    return 90.0 - math.degrees(math.acos(max(-1.0, min(1.0, dot_normal))))

# --- Physics Functions ---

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

# --- Config Loading ---

def load_rail_config(config_file, ball_radius=BALL_RADIUS):
    if not os.path.exists(config_file):
        print(f"[ERROR] Config file not found: {config_file}")
        return [], [], [], []

    try:
        with open(config_file, 'r') as f:
            data = json.load(f)

        rails_list = []
        bounce_rails = []
        non_bounce_rails = []
        pocket_endpoints = []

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
            rails_list.append(Rail(start=start, end=end))

            for edge, normal in EDGE_NORMALS.items():
                if key.startswith(edge):
                    nx, ny = normal
                    # Physically offset the bounce rail by ball radius
                    phy_start = (start[0] + nx * ball_radius, start[1] + ny * ball_radius)
                    phy_end = (end[0] + nx * ball_radius, end[1] + ny * ball_radius)
                    bounce_rails.append(BounceRail(start=phy_start, end=phy_end, normal=normal))
                    break

        for key, value in data.items():
            if key.startswith("pocket_"):
                pts = get_pts(value)
                non_bounce_rails.append(Rail(start=pts[0], end=pts[1]))

        all_endpoints = set()
        for rail in rails_list:
            all_endpoints.add(rail.start)
            all_endpoints.add(rail.end)
        for pocket in non_bounce_rails:
            all_endpoints.add(pocket.start)
            all_endpoints.add(pocket.end)
        pocket_endpoints.extend(all_endpoints)

        return rails_list, bounce_rails, non_bounce_rails, pocket_endpoints

    except Exception as e:
        print(f"[ERROR] Config load failed: {e}")
        return [], [], [], []

# --- Detection Helpers ---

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

def detect_ball_by_color(hsv_image, lower_hsv, upper_hsv, mask_buffer=None):
    """Generic blob detection by color."""
    if mask_buffer is None:
        mask_buffer = np.zeros(hsv_image.shape[:2], np.uint8)

    cv2.inRange(hsv_image, lower_hsv, upper_hsv, dst=mask_buffer)
    contours, _ = cv2.findContours(mask_buffer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours: return None
    c = max(contours, key=cv2.contourArea)
    M = cv2.moments(c)
    if M["m00"] == 0: return None
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
