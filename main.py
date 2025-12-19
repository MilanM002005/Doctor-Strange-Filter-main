import cv2 as cv
import mediapipe as mp
import json
import math
import random

from functions import (
    position_data,
    calculate_distance,
    draw_line,
    overlay_image
)

# ---------------- CONFIG ---------------- #

def load_config(path="config.json"):
    with open(path, "r") as f:
        return json.load(f)

def limit_value(val, min_val, max_val):
    return max(min(val, max_val), min_val)

# ---------------- CAMERA ---------------- #

def initialize_camera(config):
    cap = cv.VideoCapture(config["camera"]["device_id"])
    cap.set(cv.CAP_PROP_FRAME_WIDTH, config["camera"]["width"])
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, config["camera"]["height"])
    if not cap.isOpened():
        raise RuntimeError("Webcam not found")
    return cap

# ---------------- UTILS ---------------- #

def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def normalize(val, min_val, max_val):
    return max(0.0, min(1.0, (val - min_val) / (max_val - min_val)))

def draw_sparks(frame, center, intensity=1):
    h, w, _ = frame.shape
    cx, cy = center

    for _ in range(12 * intensity):
        angle = random.uniform(0, 2 * math.pi)
        radius = random.randint(10, 45 * intensity)
        x = int(cx + radius * math.cos(angle))
        y = int(cy + radius * math.sin(angle))

        if 0 <= x < w and 0 <= y < h:
            cv.circle(frame, (x, y), 2, (0, 165, 255), -1)

# ---------------- IMAGES ---------------- #

def load_images(config):
    inner = cv.imread(config["overlay"]["inner_circle_path"], -1)
    outer = cv.imread(config["overlay"]["outer_circle_path"], -1)
    portal = cv.imread(config["overlay"]["portal_path"], -1)

    if inner is None or outer is None or portal is None:
        raise FileNotFoundError("Overlay images missing")

    return inner, outer, portal

# ---------------- SAFE OVERLAY ---------------- #

def safe_overlay(frame, overlay, x, y, size):
    h, w, _ = frame.shape
    max_w = w - x
    max_h = h - y
    final_size = min(size[0], max_w, max_h)

    if final_size <= 0:
        return frame

    return overlay_image(
        overlay,
        frame,
        x,
        y,
        (final_size, final_size)
    )

# ---------------- FRAME PROCESSING ---------------- #

def process_frame(frame, hands, config, inner_circle, outer_circle, portal_img, deg):
    h, w, _ = frame.shape
    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    results = hands.process(rgb)

    open_palms = []
    palm_sizes = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm = [(int(l.x * w), int(l.y * h)) for l in hand_landmarks.landmark]

            (wrist, thumb_tip, index_mcp, index_tip,
             middle_mcp, middle_tip, ring_tip, pinky_tip) = position_data(lm)

            wrist_index_dist = calculate_distance(wrist, index_mcp)
            index_pinky_dist = calculate_distance(index_tip, pinky_tip)
            ratio = index_pinky_dist / wrist_index_dist

            if ratio >= 1.25:
                open_palms.append(middle_mcp)
                palm_sizes.append(wrist_index_dist)

            elif 0.5 < ratio < 1.25:
                fingers = [thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip]
                for finger in fingers:
                    frame = draw_line(
                        frame, wrist, finger,
                        tuple(config["line_settings"]["color"]),
                        config["line_settings"]["thickness"]
                    )

    # ================= EFFECT DECISION ================= #

    # -------- ONE HAND → MAGIC RING --------
    if len(open_palms) == 1:
        cx, cy = open_palms[0]
        diameter = int(palm_sizes[0] * config["overlay"]["shield_size_multiplier"])

        deg = (deg + config["overlay"]["rotation_degree_increment"]) % 360

        M1 = cv.getRotationMatrix2D(
            (outer_circle.shape[1] // 2, outer_circle.shape[0] // 2),
            deg, 1.0
        )
        M2 = cv.getRotationMatrix2D(
            (inner_circle.shape[1] // 2, inner_circle.shape[0] // 2),
            -deg, 1.0
        )

        outer_rot = cv.warpAffine(outer_circle, M1, (outer_circle.shape[1], outer_circle.shape[0]))
        inner_rot = cv.warpAffine(inner_circle, M2, (inner_circle.shape[1], inner_circle.shape[0]))

        x1 = limit_value(cx - diameter // 2, 0, w - 1)
        y1 = limit_value(cy - diameter // 2, 0, h - 1)

        frame = safe_overlay(frame, outer_rot, x1, y1, (diameter, diameter))
        frame = safe_overlay(frame, inner_rot, x1, y1, (diameter, diameter))

    # -------- TWO HANDS → PORTAL --------
    elif len(open_palms) == 2:
        p1, p2 = open_palms
        dist = euclidean(p1, p2)
        scale = normalize(dist, 100, 350)

        diameter = int(300 * (0.7 + scale * 1.5))
        cx = int((p1[0] + p2[0]) / 2)
        cy = int((p1[1] + p2[1]) / 2)

        deg = (deg + scale * 5) % 360

        M = cv.getRotationMatrix2D(
            (portal_img.shape[1] // 2, portal_img.shape[0] // 2),
            deg, 1.0
        )

        portal_rot = cv.warpAffine(
            portal_img,
            M,
            (portal_img.shape[1], portal_img.shape[0])
        )

        x1 = limit_value(cx - diameter // 2, 0, w - 1)
        y1 = limit_value(cy - diameter // 2, 0, h - 1)

        draw_sparks(frame, (cx, cy), intensity=4)
        frame = safe_overlay(frame, portal_rot, x1, y1, (diameter, diameter))

    return frame, deg

# ---------------- MAIN ---------------- #

def main():
    config = load_config()
    cap = initialize_camera(config)
    inner_circle, outer_circle, portal_img = load_images(config)

    hands = mp.solutions.hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    deg = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv.flip(frame, 1)
            frame, deg = process_frame(
                frame, hands, config,
                inner_circle, outer_circle, portal_img, deg
            )

            cv.imshow("Doctor Strange Portal", frame)
            if cv.waitKey(1) & 0xFF == ord(config["keybindings"]["quit_key"]):
                break
    finally:
        cap.release()
        cv.destroyAllWindows()

if __name__ == "__main__":
    main()
