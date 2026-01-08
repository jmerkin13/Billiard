import cv2
import numpy as np
import mss
import time
import traceback
import json
import os
from pynput import keyboard
from collections import namedtuple
import math

# --- Configuration ---
MONITOR = {"top": 75, "left": 2151, "width": 1380, "height": 750}
WINDOW_NAME = "Pool Aim Detection"
CONFIG_FILE = "rail_calibration.json"
TARGET_FPS = 45
FRAME_TIME = 1.0 / TARGET_FPS

# --- Ball and Bounce Settings ---
BALL_RADIUS = 18
MAX_BOUNCES = 2
POCKET_THRESHOLD = 9  # Pixels from any rail endpoint to count as pocket

# --- HSV Color Ranges ---
# Ghostball (Pink)
LOWER_PINK = np.array([147, 215, 0])
UPPER_PINK = np.array([180, 255, 255])

# Aim Line (White)
LOWER_WHITE = np.array([0, 35, 184])
UPPER_WHITE = np.array([132, 124, 255])

# Cueball (Purple)
LOWER_PURPLE = np.array([115, 50, 50])
UPPER_PURPLE = np.array([180, 255, 219])

# --- Detection Parameters ---
ROI_RADIUS = 70
MIN_PIXELS = 20

# --- Named Tuples for Rail Data ---
Rail = namedtuple('Rail', ['start', 'end'])
BounceRail = namedtuple('BounceRail', ['start', 'end', 'normal'])
BounceInfo = namedtuple('BounceInfo', ['point', 'incident_angle', 'rail_idx'])

# --- Global Rail Storage ---
RAILS_LIST = []        # Visual only
BOUNCE_RAILS = []      # Physics collision
NON_BOUNCE_RAILS = []  # Pockets
POCKET_ENDPOINTS = []  # Cached endpoints

# --- Rail Names ---
RAIL_NAMES = ["top_left", "top_right", "bottom_left", "bottom_right", "left", "right"]


# ---------------- Configuration Loader ---------------- #

def load_rail_config():
    global RAILS_LIST, BOUNCE_RAILS, NON_BOUNCE_RAILS, POCKET_ENDPOINTS

    if not os.path.exists(CONFIG_FILE):
        print(f"WARNING: {CONFIG_FILE} not found. Using empty rail lists.")
        return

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

        print(f"Loaded Config: {len(RAILS_LIST)} Standard Rails, {len(NON_BOUNCE_RAILS)} Pockets.")

    except Exception as e:
        print(f"Error loading config file: {e}")
        traceback.print_exc()


# ---------------- Detection ---------------- #

def detect_ghostball(hsv_image, mask_pink):
    """Detects the target ghostball (Pink)."""
    cv2.inRange(hsv_image, LOWER_PINK, UPPER_PINK, dst=mask_pink)
    contours, _ = cv2.findContours(mask_pink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    M = cv2.moments(c)
    if M["m00"] == 0:
        return None
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

def detect_cueball(hsv_image, mask_purple):
    """Detects the cueball using the Purple mask."""
    cv2.inRange(hsv_image, LOWER_PURPLE, UPPER_PURPLE, dst=mask_purple)
    contours, _ = cv2.findContours(mask_purple, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    M = cv2.moments(c)
    if M["m00"] == 0:
        return None
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

def get_circular_roi(image, center, radius, roi_buffer, mask_circle):
    cx, cy = center
    h, w = image.shape[:2]

    x0 = max(0, cx - radius)
    y0 = max(0, cy - radius)
    x1 = min(w, cx + radius)
    y1 = min(h, cy + radius)

    rw, rh = x1 - x0, y1 - y0
    if rw <= 0 or rh <= 0:
        return None, None

    roi = roi_buffer[:rh, :rw]
    mask = mask_circle[:rh, :rw]

    roi[:] = image[y0:y1, x0:x1]
    mask[:] = 0
    cv2.circle(mask, (cx - x0, cy - y0), radius, 255, -1)
    cv2.bitwise_and(roi, roi, dst=roi, mask=mask)

    return roi, (x0, y0, rw, rh)


def detect_aim_direction_fitline(image_roi, roi_rect, ghostball_center, hsv_roi, mask_white):
    """Calculates direction based on white aim lines near the ghostball."""
    h, w = image_roi.shape[:2]
    hsv = hsv_roi[:h, :w]
    mask = mask_white[:h, :w]

    cv2.cvtColor(image_roi, cv2.COLOR_BGR2HSV, dst=hsv)
    cv2.inRange(hsv, LOWER_WHITE, UPPER_WHITE, dst=mask)

    points = cv2.findNonZero(mask)
    if points is None or len(points) < MIN_PIXELS:
        return None

    points = points.reshape(-1, 2).astype(np.float32)

    line = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy = line[0][0], line[1][0]

    x_roi, y_roi, _, _ = roi_rect
    gbx, gby = ghostball_center

    mean = points.mean(axis=0)
    mean_x = mean[0] + x_roi
    mean_y = mean[1] + y_roi

    to_mean = (mean_x - gbx, mean_y - gby)
    if vx * to_mean[0] + vy * to_mean[1] < 0:
        vx, vy = -vx, -vy

    mag = np.hypot(vx, vy)
    return None if mag == 0 else (vx / mag, vy / mag)


# ---------------- Geometry ---------------- #

def get_distance_sq_to_segment(point, start, end):
    """Calculates squared distance from point to line segment."""
    px, py = point
    x1, y1 = start
    x2, y2 = end
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return (px - x1)**2 + (py - y1)**2
    
    t = ((px - x1) * dx + (py - y1) * dy) / (dx*dx + dy*dy)
    t = max(0, min(1, t))
    
    cx = x1 + t * dx
    cy = y1 + t * dy
    return (px - cx)**2 + (py - cy)**2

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
    if abs(denom) < 1e-9:
        return None

    t = ((x1 - ox) * sy - (y1 - oy) * sx) / denom
    u = ((x1 - ox) * dy - (y1 - oy) * dx) / denom

    if t > 1e-6 and 0 <= u <= 1:
        return (ox + dx * t, oy + dy * t, t)
    return None

def ray_circle_intersection(origin, direction, center, radius):
    ox, oy = origin
    dx, dy = direction
    cx, cy = center
    fx, fy = ox - cx, oy - cy
    a = dx * dx + dy * dy
    b = 2 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return None
    sqrt_disc = np.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2 * a)
    t2 = (-b + sqrt_disc) / (2 * a)
    if t1 > 1e-6: return t1
    if t2 > 1e-6: return t2
    return None

def calculate_incident_angle(dir_vec, rail_idx):
    rail = BOUNCE_RAILS[rail_idx]
    normal = rail.normal
    inc_x, inc_y = -dir_vec[0], -dir_vec[1]
    dot_normal = abs(inc_x * normal[0] + inc_y * normal[1])
    angle_from_normal = math.degrees(math.acos(min(1.0, dot_normal)))
    angle_from_rail = 90.0 - angle_from_normal
    return angle_from_rail

def calculate_aim_path(start, direction):
    segments = []
    bounces = []
    pos = start
    dir_vec = direction
    last_rail = -1

    for bounce in range(MAX_BOUNCES + 1):
        hit = None
        rail_idx = -1
        best_t = float("inf")
        hit_type = "none"
        pocket_hit = None
        pocket_t = float("inf")

        # 0. Check Pocket Zones
        for pt in POCKET_ENDPOINTS:
            t = ray_circle_intersection(pos, dir_vec, pt, POCKET_THRESHOLD)
            if t and t < pocket_t:
                pocket_hit = (pos[0] + dir_vec[0] * t, pos[1] + dir_vec[1] * t, t)
                pocket_t = t

        if pocket_hit:
            hit = pocket_hit
            best_t = pocket_t
            hit_type = "pocket_zone"
        else:
            # 1. Check Standard Bounce Rails
            for i, rail in enumerate(BOUNCE_RAILS):
                if i == last_rail: continue
                r = ray_segment_intersection(pos, dir_vec, rail.start, rail.end)
                if r and r[2] < best_t:
                    hit = r
                    rail_idx = i
                    best_t = r[2]
                    hit_type = "bounce"

            # 2. Check Pockets (Non-Bounce)
            for pocket in NON_BOUNCE_RAILS:
                r = ray_segment_intersection(pos, dir_vec, pocket.start, pocket.end)
                if r and r[2] < best_t:
                    hit = r
                    best_t = r[2]
                    hit_type = "pocket"

        if hit is None:
            # Just extend straight if no hit
            end = (pos[0] + dir_vec[0] * 3000, pos[1] + dir_vec[1] * 3000)
            segments.append((pos, end))
            break

        hit_point = (hit[0], hit[1])

        if hit_type == "pocket" or hit_type == "pocket_zone":
            end_x = hit_point[0] + dir_vec[0] * 30
            end_y = hit_point[1] + dir_vec[1] * 30
            segments.append((pos, (end_x, end_y)))
            break

        else:
            incident_angle = calculate_incident_angle(dir_vec, rail_idx)
            bounces.append(BounceInfo(point=hit_point, incident_angle=incident_angle, rail_idx=rail_idx))
            segments.append((pos, hit_point))
            
            if bounce < MAX_BOUNCES:
                dir_vec = reflect_vector(dir_vec[0], dir_vec[1], BOUNCE_RAILS[rail_idx].normal)
                pos = (hit_point[0] + dir_vec[0] * 0.5, hit_point[1] + dir_vec[1] * 0.5)
                last_rail = rail_idx
            else:
                break

    return segments, bounces


# ---------------- Drawing ---------------- #

def draw_semitransparent_ball(image, center, radius, color, alpha=0.4):
    overlay = image.copy()
    cv2.circle(overlay, (int(center[0]), int(center[1])), radius, color, -1)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)

def draw_overlay(frame, out, ghostball_center, cueball_center, aim_data, show_rails, fps, bounces, aim_mode):
    np.copyto(out, frame)

    if show_rails:
        for r in RAILS_LIST:
            cv2.line(out, r.start, r.end, (0, 0, 0), 1)
        for pocket in NON_BOUNCE_RAILS:
            cv2.line(out, pocket.start, pocket.end, (255, 255, 0), 1)

    if aim_data:
        segments, _ = aim_data
        for s, e in segments:
            cv2.line(out, (int(s[0]), int(s[1])), (int(e[0]), int(e[1])), (0, 0, 0), 1)
        
        for bounce_info in bounces:
            draw_semitransparent_ball(out, bounce_info.point, BALL_RADIUS, (0, 165, 255), alpha=0.5)
            cv2.circle(out, (int(bounce_info.point[0]), int(bounce_info.point[1])), 2, (0, 0, 255), -1)

    # Draw Centers
    if ghostball_center:
        out[ghostball_center[1], ghostball_center[0]] = (0, 255, 0)
    
    if cueball_center and aim_mode == 1:
        cv2.circle(out, cueball_center, 3, (255, 0, 255), -1)

    # --- Draw Status Bar at Bottom ---
    h = out.shape[0]
    bar_y = h - 25
    
    overlay = out.copy()
    cv2.rectangle(overlay, (0, bar_y - 5), (out.shape[1], h), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.7, out, 0.3, 0, out)
    
    # Mode + FPS on left
    mode_str = "Mode: WHITE LINE" if aim_mode == 0 else "Mode: CUE LINE"
    status_text = f"{mode_str}  |  FPS: {fps:.1f}"
    cv2.putText(out, status_text, (10, bar_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    
    # Bounce angles on right
    if bounces:
        angle_parts = []
        for i, b in enumerate(bounces):
            rail_name = RAIL_NAMES[b.rail_idx] if b.rail_idx < len(RAIL_NAMES) else f"rail_{b.rail_idx}"
            angle_parts.append(f"B{i+1}: {rail_name} {b.incident_angle:.1f}°")
        angle_text = "  |  ".join(angle_parts)
        (text_w, _), _ = cv2.getTextSize(angle_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        text_x = out.shape[1] - text_w - 10
        cv2.putText(out, angle_text, (text_x, bar_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)


# ---------------- Main ---------------- #

def main():
    try:
        load_rail_config()

        running = [True]
        show_rails = [True]
        aim_mode = [0]  # 0 = White Line Detect, 1 = Cueball to Ghostball Vector
        
        fps = 0.0
        fps_update_interval = 0.5
        frame_count = 0
        fps_timer = time.perf_counter()

        def on_key(key):
            if hasattr(key, "char"):
                if key.char in ("q", "Q"):
                    running[0] = False
                if key.char in ("r", "R"):
                    show_rails[0] = not show_rails[0]
                if key.char in ("l", "L"):
                    print("Reloading config...")
                    load_rail_config()
                if key.char in ("m", "M"):
                    aim_mode[0] = 1 - aim_mode[0]
                    mode_name = "WHITE LINE" if aim_mode[0] == 0 else "CUE LINE"
                    print(f"Switched Aim Mode to: {mode_name}")

        listener = keyboard.Listener(on_press=on_key)
        listener.start()

        with mss.mss() as sct:
            frame = np.zeros((MONITOR["height"], MONITOR["width"], 3), np.uint8)
            hsv_frame = np.zeros_like(frame)
            out = np.zeros_like(frame)
            mask_pink = np.zeros(frame.shape[:2], np.uint8)
            mask_purple = np.zeros(frame.shape[:2], np.uint8) 

            roi_size = ROI_RADIUS * 2
            roi_buffer = np.zeros((roi_size, roi_size, 3), np.uint8)
            hsv_roi = np.zeros((roi_size, roi_size, 3), np.uint8)
            mask_white = np.zeros((roi_size, roi_size), np.uint8)
            mask_circle = np.zeros((roi_size, roi_size), np.uint8)

            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            window_initialized = False

            print(f"Starting {WINDOW_NAME}.")
            print("Controls: 'Q'=Quit, 'R'=Toggle Rails, 'L'=Reload Config, 'M'=Toggle Mode.")

            while running[0]:
                frame_start = time.perf_counter()

                frame[:] = np.asarray(sct.grab(MONITOR))[:, :, :3]
                cv2.cvtColor(frame, cv2.COLOR_BGR2HSV, dst=hsv_frame)

                if not window_initialized:
                    cv2.resizeWindow(WINDOW_NAME, MONITOR["width"], MONITOR["height"])
                    window_initialized = True

                gb = detect_ghostball(hsv_frame, mask_pink)
                cb = None
                
                aim_data = None
                bounces = []

                if gb:
                    # --- MODE 0: WHITE LINE DETECTION ---
                    # Strictly follows the white pixel overlay
                    if aim_mode[0] == 0:
                        roi, rect = get_circular_roi(frame, gb, ROI_RADIUS, roi_buffer, mask_circle)
                        if roi is not None:
                            direction = detect_aim_direction_fitline(roi, rect, gb, hsv_roi, mask_white)
                            if direction:
                                segments, bounces = calculate_aim_path((float(gb[0]), float(gb[1])), direction)
                                aim_data = (segments, bounces)

                    # --- MODE 1: CUE LINE (Cueball Path) ---
                    # Line from cueball through ghostball, with bounce physics
                    elif aim_mode[0] == 1:
                        cb = detect_cueball(hsv_frame, mask_purple)
                        if cb:
                            dx = gb[0] - cb[0]
                            dy = gb[1] - cb[1]
                            mag = math.hypot(dx, dy)
                            
                            if mag > 0:
                                direction = (dx / mag, dy / mag)
                                # Start from cueball, go through ghostball with bounces
                                segments, bounces = calculate_aim_path((float(cb[0]), float(cb[1])), direction)
                                aim_data = (segments, bounces)

                draw_overlay(frame, out, gb, cb, aim_data, show_rails[0], fps, bounces, aim_mode[0])
                cv2.imshow(WINDOW_NAME, out)
                cv2.waitKey(1)

                frame_count += 1
                elapsed_fps = time.perf_counter() - fps_timer
                if elapsed_fps >= fps_update_interval:
                    fps = frame_count / elapsed_fps
                    frame_count = 0
                    fps_timer = time.perf_counter()

                elapsed = time.perf_counter() - frame_start
                if elapsed < FRAME_TIME:
                    time.sleep(FRAME_TIME - elapsed)

        listener.stop()
        cv2.destroyAllWindows()

    except Exception as e:
        print("\nCRITICAL ERROR:")
        traceback.print_exc()
        input("\nPress Enter to close...")


if __name__ == "__main__":
    main()
