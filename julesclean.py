import cv2
import numpy as np
import mss
import time
import traceback
import math
from pynput import keyboard

# Shared Utilities
import pool_utils

# --- Configuration ---
MONITOR = {"top": 75, "left": 2151, "width": 1380, "height": 750}
WINDOW_NAME = "Pool Aim Detection"
CONFIG_FILE = "rail_calibration.json"
TARGET_FPS = 45
FRAME_TIME = 1.0 / TARGET_FPS

# --- Ball and Bounce Settings ---
BALL_RADIUS = pool_utils.BALL_RADIUS
MAX_BOUNCES = 2
POCKET_THRESHOLD = 9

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

# --- Global Rail Storage ---
RAILS_LIST = []        # Visual only
BOUNCE_RAILS = []      # Physics collision
NON_BOUNCE_RAILS = []  # Pockets
POCKET_ENDPOINTS = []  # Cached endpoints

RAIL_NAMES = ["top_left", "top_right", "bottom_left", "bottom_right", "left", "right"]

# ---------------- Detection ---------------- #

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


# ---------------- Geometry & Physics ---------------- #

def calculate_aim_path(start, direction, initial_speed_px=800.0):
    """
    Calculates the path of the ball including bounces and friction deceleration.
    
    Args:
        start: (x, y) tuple
        direction: (dx, dy) normalized vector
        initial_speed_px: Speed in pixels/second (default ~1.5 m/s)
    
    Returns:
        (segments, bounces): List of line segments and bounce events
    """
    segments = []
    bounces = []

    pos = list(start)
    vel = [direction[0] * initial_speed_px, direction[1] * initial_speed_px]

    last_rail = -1
    dt_step = 1.0 / 60.0 # Simulation time step (60Hz)

    # Safety loop limit to prevent infinite loops (though physics should stop it)
    max_steps = 1000

    # Trace the path until speed is 0 or we hit max bounces
    current_bounce = 0

    # Current segment start
    seg_start = tuple(pos)

    simulating = True
    steps = 0

    while simulating and steps < max_steps:
        steps += 1

        # Calculate next position based on velocity
        next_pos = [pos[0] + vel[0] * dt_step, pos[1] + vel[1] * dt_step]

        # Check for collisions along this small step
        # Create a ray for this step
        step_dir = (vel[0], vel[1]) # Direction is velocity
        step_dist = math.hypot(vel[0], vel[1]) * dt_step

        if step_dist < 0.1: # Stopped
            break

        norm_dir = (vel[0] / step_dist * step_dist, vel[1] / step_dist * step_dist) # Actually simpler:
        norm_dir = (vel[0] / math.hypot(vel[0], vel[1]), vel[1] / math.hypot(vel[0], vel[1]))

        # Raycast for collisions
        hit = None
        rail_idx = -1
        best_t = float("inf")
        hit_type = "none"

        # 1. Check Pockets
        for pt in POCKET_ENDPOINTS:
            t = pool_utils.ray_circle_intersection(pos, norm_dir, pt, POCKET_THRESHOLD)
            if t is not None and t < step_dist and t < best_t:
                hit = (pos[0] + norm_dir[0] * t, pos[1] + norm_dir[1] * t)
                best_t = t
                hit_type = "pocket_zone"

        # 2. Check Standard Bounce Rails
        if not hit:
            for i, rail in enumerate(BOUNCE_RAILS):
                if i == last_rail: continue # Don't hit the same rail twice immediately
                r = pool_utils.ray_segment_intersection(pos, norm_dir, rail.start, rail.end)
                if r and r[2] < step_dist and r[2] < best_t:
                    hit = r
                    rail_idx = i
                    best_t = r[2]
                    hit_type = "bounce"

        # 3. Check Pocket Lines (Non-Bounce)
        if not hit:
            for pocket in NON_BOUNCE_RAILS:
                r = pool_utils.ray_segment_intersection(pos, norm_dir, pocket.start, pocket.end)
                if r and r[2] < step_dist and r[2] < best_t:
                    hit = r
                    best_t = r[2]
                    hit_type = "pocket"

        if hit:
            # Collision happened
            hit_point = (hit[0], hit[1])
            segments.append((seg_start, hit_point))
            pos = list(hit_point)

            if hit_type in ["pocket", "pocket_zone"]:
                # Visualize entering pocket
                end_in_pocket = (hit_point[0] + norm_dir[0] * 30, hit_point[1] + norm_dir[1] * 30)
                segments.append((hit_point, end_in_pocket))
                simulating = False

            elif hit_type == "bounce":
                if current_bounce < MAX_BOUNCES:
                    # Calculate reflection
                    normal = BOUNCE_RAILS[rail_idx].normal
                    # Reflect Velocity Vector
                    vel[0], vel[1] = pool_utils.reflect_vector(vel[0], vel[1], normal)

                    # Log Bounce
                    inc_angle = pool_utils.calculate_incident_angle(norm_dir, normal)
                    bounces.append(pool_utils.BounceInfo(point=hit_point, incident_angle=inc_angle, rail_idx=rail_idx))

                    # Nudge position slightly off rail to prevent stuck loop
                    pos[0] += vel[0] * 0.001
                    pos[1] += vel[1] * 0.001

                    seg_start = tuple(pos)
                    last_rail = rail_idx
                    current_bounce += 1
                else:
                    simulating = False
        else:
            # No collision, just move
            pos = next_pos
            
            # Apply Friction
            vel[0], vel[1] = pool_utils.apply_cloth_friction(vel[0], vel[1], dt_step)

            # Check if stopped
            if math.hypot(vel[0], vel[1]) < 2.0:
                segments.append((seg_start, tuple(pos)))
                simulating = False

    if simulating and steps == max_steps:
        # Just close the last segment
        segments.append((seg_start, tuple(pos)))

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
        global RAILS_LIST, BOUNCE_RAILS, NON_BOUNCE_RAILS, POCKET_ENDPOINTS
        RAILS_LIST, BOUNCE_RAILS, NON_BOUNCE_RAILS, POCKET_ENDPOINTS = pool_utils.load_rail_config(CONFIG_FILE, BALL_RADIUS)

        print(f"Loaded Config: {len(RAILS_LIST)} Standard Rails, {len(NON_BOUNCE_RAILS)} Pockets.")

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
                    RAILS_LIST, BOUNCE_RAILS, NON_BOUNCE_RAILS, POCKET_ENDPOINTS = pool_utils.load_rail_config(CONFIG_FILE, BALL_RADIUS)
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

                gb = pool_utils.detect_ball_by_color(hsv_frame, LOWER_PINK, UPPER_PINK, mask_pink)
                cb = None
                
                aim_data = None
                bounces = []

                if gb:
                    # --- MODE 0: WHITE LINE DETECTION ---
                    # Strictly follows the white pixel overlay
                    if aim_mode[0] == 0:
                        roi, rect = pool_utils.get_circular_roi(frame, gb, ROI_RADIUS, roi_buffer, mask_circle)
                        if roi is not None:
                            direction = detect_aim_direction_fitline(roi, rect, gb, hsv_roi, mask_white)
                            if direction:
                                # Using physics engine now
                                segments, bounces = calculate_aim_path((float(gb[0]), float(gb[1])), direction)
                                aim_data = (segments, bounces)

                    # --- MODE 1: CUE LINE (Cueball Path) ---
                    # Line from cueball through ghostball, with bounce physics
                    elif aim_mode[0] == 1:
                        cb = pool_utils.detect_ball_by_color(hsv_frame, LOWER_PURPLE, UPPER_PURPLE, mask_purple)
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
