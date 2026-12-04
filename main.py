import cv2
import mediapipe as mp
import numpy as np
import time

# ==========================================================
# EYE CONTROLLED COMMUNICATION
# ==========================================================

# ---------- Detection settings ----------
MAX_PEOPLE = 5
CLOSED_FRAMES = 2           # frames an eye must stay below threshold
TRACK_DISTANCE = 130
TRACK_TIMEOUT = 2.0

# An eye counts as closed when its EAR drops below a share of THAT
# person's open-eye EAR. This stops "looking down" (eyelid lowered)
# from being mistaken for a closed eye.
EAR_CLOSE_RATIO = 0.55
EAR_MIN_THRESHOLD = 0.09
EAR_MAX_THRESHOLD = 0.19
EAR_BASELINE_START = 0.30

WINK_MIN_TIME = 0.15        # shortest closure counted as a wink
WINK_MAX_TIME = 1.5         # longest closure counted as a wink
WINK_OPEN_MARGIN = 0.03     # the other eye must be clearly open
BLINK_MAX_TIME = 0.7        # longer closures are "resting", not a blink
DOUBLE_BLINK_GAP = 0.9      # max time between the two blinks
BLINK_SETTLE = 0.35         # gaze is ignored this long after eyes reopen

# ---------- Gaze settings ----------
GAZE_DWELL = 0.30           # look this long to make the first move
GAZE_REPEAT = 0.65          # keep looking: move again every X seconds
GAZE_ZONE_X = 0.35          # share of calibrated range = a sideways "look"
GAZE_ZONE_Y = 0.30          # share of calibrated range = an up/down "look"
GAZE_SMOOTHING = 0.4        # 0..1, higher = faster but noisier
VERT_LID_WEIGHT = 0.15      # extra weight for iris position between eyelids

# ---------- Calibration settings ----------
CALIB_SETTLE = 1.6          # seconds to move your eyes to the dot
CALIB_COLLECT = 1.2         # seconds recorded per step
CALIB_MIN_SAMPLES = 6
CALIB_MIN_RANGE = 0.008     # smallest accepted eye movement

NOTICE_TIME = 1.5
OVERLAY_SMOOTHING = 0.5     # eye outline smoothing (less jitter)

# 15 communication choices: 3 rows x 5 columns
WORDS = [
    "YES", "NO", "HELP", "PLEASE", "THANK YOU",
    "WATER", "FOOD", "PAIN", "TIRED", "REST",
    "STOP", "HOT", "COLD", "BATHROOM", "CALL FAMILY"
]

GRID_ROWS = 3
GRID_COLS = 5

CALIB_STEPS = [
    ("CENTER", "Look at the dot in the CENTRE of the window"),
    ("LEFT", "Look at the dot on the far LEFT edge of the window"),
    ("RIGHT", "Look at the dot on the far RIGHT edge of the window"),
    ("UP", "Look at the dot at the TOP edge of the window"),
    ("DOWN", "Look DOWN at the bottom dot - eyes open, head still"),
]

# Used until you press K and calibrate
DEFAULT_CALIBRATION = {
    "cx": 0.0, "cy": 0.0,
    "left": 0.10, "right": 0.10,
    "up": 0.05, "down": 0.05
}

# ---------- Window layout (all pixel values) ----------
CANVAS_W = 1290
CANVAS_H = 680

CAM_W = 640
CAM_H = 480
CAM_PANEL = (20, 72, 680, 572)      # x1, y1, x2, y2
CAM_X = 30
CAM_Y = 82

RIGHT_X1 = 696
RIGHT_X2 = 1270

CELL_W = 102
CELL_H = 48
CELL_GAP = 8

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------- Colours (written as RGB, converted to OpenCV's BGR) ----------

def rgb(r, g, b):
    return (b, g, r)


BG = rgb(15, 21, 32)                # deep navy
PANEL = rgb(24, 33, 47)
PANEL_BORDER = rgb(44, 58, 78)
CARD = rgb(32, 44, 61)
CARD_BORDER = rgb(58, 74, 96)
CARD_SELECTED = rgb(33, 86, 96)
CYAN = rgb(94, 170, 182)            # muted cyan
CYAN_BRIGHT = rgb(140, 222, 230)
WHITE = rgb(232, 238, 244)
GREY = rgb(140, 156, 174)
GREEN = rgb(110, 200, 150)
AMBER = rgb(235, 175, 80)

# ---------- MediaPipe eye landmarks ----------
# The preview is MIRRORED before it goes to MediaPipe. MediaPipe's indices
# are tied to the image side, not to anatomy: 33/133 is the eye on the
# LEFT side of the image, 362/263 the eye on the RIGHT side. In a mirrored
# preview, the left side of the image shows YOUR left eye. So:
#   33-group  = your LEFT eye
#   362-group = your RIGHT eye
USER_LEFT_EYE = [33, 160, 158, 133, 153, 144]
USER_RIGHT_EYE = [362, 385, 387, 263, 373, 380]

USER_LEFT_CONTOUR = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246
]

USER_RIGHT_CONTOUR = [
    362, 398, 384, 385, 386, 387, 388, 466,
    263, 249, 390, 373, 374, 380, 381, 382
]

# (iris landmarks, corner image-left, corner image-right, upper lid, lower lid)
EYE_GAZE_SETS = [
    ([468, 469, 470, 471, 472], 33, 133, 159, 145),
    ([473, 474, 475, 476, 477], 362, 263, 386, 374),
]


# -------------------- DRAWING HELPERS --------------------

def draw_text(image, text, position, colour=WHITE, scale=0.5, thickness=1):
    cv2.putText(
        image, str(text), (int(position[0]), int(position[1])),
        FONT, scale, colour, thickness, cv2.LINE_AA
    )


def text_width(text, scale, thickness=1):
    return cv2.getTextSize(text, FONT, scale, thickness)[0][0]


def draw_text_centered(image, text, cx, cy, colour, scale, thickness=1):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    draw_text(
        image, text, (cx - tw / 2, cy + th / 2),
        colour, scale, thickness
    )


def fit_tail(text, scale, max_width):
    """Keep the END of a long text so the newest words stay visible."""
    if text_width(text, scale) <= max_width:
        return text

    while len(text) > 1 and text_width("..." + text, scale) > max_width:
        text = text[1:]

    return "..." + text


def build_sentence(words):
    """Turn the selected words into a readable sentence."""
    text = " ".join(word.lower() for word in words)
    return text[0].upper() + text[1:] + "."


def wrap_text(text, scale, max_width):
    """Split text into lines that fit inside max_width."""
    lines = []
    current = ""

    for word in text.split(" "):
        trial = (current + " " + word).strip()

        if text_width(trial, scale) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word

    if current:
        lines.append(current)

    return lines


def rounded_box(image, x1, y1, x2, y2, colour, radius=10, thickness=-1):
    radius = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    if thickness == -1:
        cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), colour, -1)
        cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), colour, -1)
        cv2.circle(image, (x1 + radius, y1 + radius), radius, colour, -1, cv2.LINE_AA)
        cv2.circle(image, (x2 - radius, y1 + radius), radius, colour, -1, cv2.LINE_AA)
        cv2.circle(image, (x1 + radius, y2 - radius), radius, colour, -1, cv2.LINE_AA)
        cv2.circle(image, (x2 - radius, y2 - radius), radius, colour, -1, cv2.LINE_AA)
    else:
        # Four straight sides + four corner arcs (no stray inner lines)
        cv2.line(image, (x1 + radius, y1), (x2 - radius, y1), colour, thickness, cv2.LINE_AA)
        cv2.line(image, (x1 + radius, y2), (x2 - radius, y2), colour, thickness, cv2.LINE_AA)
        cv2.line(image, (x1, y1 + radius), (x1, y2 - radius), colour, thickness, cv2.LINE_AA)
        cv2.line(image, (x2, y1 + radius), (x2, y2 - radius), colour, thickness, cv2.LINE_AA)

        axes = (radius, radius)
        cv2.ellipse(image, (x1 + radius, y1 + radius), axes, 180, 0, 90, colour, thickness, cv2.LINE_AA)
        cv2.ellipse(image, (x2 - radius, y1 + radius), axes, 270, 0, 90, colour, thickness, cv2.LINE_AA)
        cv2.ellipse(image, (x1 + radius, y2 - radius), axes, 90, 0, 90, colour, thickness, cv2.LINE_AA)
        cv2.ellipse(image, (x2 - radius, y2 - radius), axes, 0, 0, 90, colour, thickness, cv2.LINE_AA)


def draw_panel(image, x1, y1, x2, y2):
    rounded_box(image, x1, y1, x2, y2, PANEL, 12)
    rounded_box(image, x1, y1, x2, y2, PANEL_BORDER, 12, 1)


def get_points(landmarks, indexes, width, height):
    return np.array([
        [landmarks[i].x * width, landmarks[i].y * height]
        for i in indexes
    ], dtype=np.float32)


def calculate_ear(points):
    vertical_1 = np.linalg.norm(points[1] - points[5])
    vertical_2 = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])

    if horizontal == 0:
        return 1.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def crop_to_camera_aspect(frame):
    """Centre-crop the webcam image to the 4:3 preview shape."""
    height, width = frame.shape[:2]
    target = CAM_W / CAM_H

    if width / height > target:
        new_width = int(height * target)
        x0 = (width - new_width) // 2
        frame = frame[:, x0:x0 + new_width]

    elif width / height < target:
        new_height = int(width / target)
        y0 = (height - new_height) // 2
        frame = frame[y0:y0 + new_height, :]

    return np.ascontiguousarray(frame)


# -------------------- EYE OUTLINE --------------------

def smooth_closed_curve(points, rounds=2):
    """Chaikin corner cutting: turns the 16 landmarks into a smooth loop."""
    for _ in range(rounds):
        following = np.roll(points, -1, axis=0)
        first = 0.75 * points + 0.25 * following
        second = 0.25 * points + 0.75 * following

        points = np.empty((len(points) * 2, 2), dtype=np.float32)
        points[0::2] = first
        points[1::2] = second

    return points


def to_fixed(points):
    """Sub-pixel coordinates (shift=4) for smooth anti-aliased curves."""
    return np.round(points * 16).astype(np.int32)


def draw_eye_overlay(frame, landmarks, contours, cache):
    """One smooth, thin line around each eye. Nothing else is drawn."""
    layer = frame.copy()

    for slot, contour in enumerate(contours):
        raw = get_points(landmarks, contour, CAM_W, CAM_H)
        old = cache.get(slot)

        if old is None:
            points = raw
        else:
            points = old + OVERLAY_SMOOTHING * (raw - old)

        cache[slot] = points

        outline = smooth_closed_curve(points, 2)

        cv2.polylines(
            layer, [to_fixed(outline)], True,
            CYAN_BRIGHT, 1, cv2.LINE_AA, 4
        )

    cv2.addWeighted(layer, 0.85, frame, 0.15, 0, frame)


# -------------------- LIVE GAZE METER --------------------

def draw_gaze_meter(canvas, sx, sy):
    """
    Two small bars on the camera image show where you are looking.
    The ticks mark the trigger points. The marker turns green when you
    have looked far enough to move the highlight.
    sx: -1 = trigger LEFT, +1 = trigger RIGHT
    sy: -1 = trigger UP,   +1 = trigger DOWN
    """
    limit = 1.5

    # ----- Horizontal bar (top of the camera image) -----
    x1, x2, y = CAM_X + 190, CAM_X + 450, CAM_Y + 20
    mid = (x1 + x2) // 2
    half = (x2 - x1) // 2

    rounded_box(canvas, x1 - 34, y - 14, x2 + 34, y + 14, PANEL, 8)

    draw_text_centered(canvas, "L", x1 - 18, y, GREY, 0.45)
    draw_text_centered(canvas, "R", x2 + 18, y, GREY, 0.45)

    cv2.line(canvas, (x1, y), (x2, y), CARD_BORDER, 3, cv2.LINE_AA)

    trigger = int(half / limit)

    for tick in (mid - trigger, mid + trigger):
        cv2.line(canvas, (tick, y - 6), (tick, y + 6), GREY, 1, cv2.LINE_AA)

    cv2.line(canvas, (mid, y - 4), (mid, y + 4), CARD_BORDER, 1, cv2.LINE_AA)

    value = max(-limit, min(limit, sx))
    marker_x = int(mid + value / limit * half)
    colour = GREEN if abs(sx) >= 1.0 else CYAN_BRIGHT

    cv2.line(canvas, (mid, y), (marker_x, y), colour, 3, cv2.LINE_AA)
    cv2.circle(canvas, (marker_x, y), 6, colour, -1, cv2.LINE_AA)

    # ----- Vertical bar (right edge of the camera image) -----
    vx = CAM_X + CAM_W - 24
    y1, y2 = CAM_Y + 110, CAM_Y + 330
    vmid = (y1 + y2) // 2
    vhalf = (y2 - y1) // 2

    rounded_box(canvas, vx - 14, y1 - 30, vx + 14, y2 + 30, PANEL, 8)

    draw_text_centered(canvas, "U", vx, y1 - 16, GREY, 0.45)
    draw_text_centered(canvas, "D", vx, y2 + 16, GREY, 0.45)

    cv2.line(canvas, (vx, y1), (vx, y2), CARD_BORDER, 3, cv2.LINE_AA)

    vtrigger = int(vhalf / limit)

    for tick in (vmid - vtrigger, vmid + vtrigger):
        cv2.line(canvas, (vx - 6, tick), (vx + 6, tick), GREY, 1, cv2.LINE_AA)

    cv2.line(canvas, (vx - 4, vmid), (vx + 4, vmid), CARD_BORDER, 1, cv2.LINE_AA)

    value = max(-limit, min(limit, sy))
    marker_y = int(vmid + value / limit * vhalf)
    colour = GREEN if abs(sy) >= 1.0 else CYAN_BRIGHT

    cv2.line(canvas, (vx, vmid), (vx, marker_y), colour, 3, cv2.LINE_AA)
    cv2.circle(canvas, (vx, marker_y), 6, colour, -1, cv2.LINE_AA)


# -------------------- WORD BOARD HELPERS --------------------

def compute_word_scale():
    """One text size for every button so the longest word still fits."""
    scale = 0.55

    for word in WORDS:
        for line in word.split(" "):
            scale = min(scale, (CELL_W - 22) / text_width(line, 1.0, 1))

    return scale


WORD_SCALE = compute_word_scale()


def draw_word_cell(canvas, x, y, word, selected):
    fill = CARD_SELECTED if selected else CARD
    border = CYAN_BRIGHT if selected else CARD_BORDER
    text_colour = CYAN_BRIGHT if selected else WHITE
    thickness = 2 if selected else 1

    rounded_box(canvas, x, y, x + CELL_W, y + CELL_H, fill, 9)
    rounded_box(canvas, x, y, x + CELL_W, y + CELL_H, border, 9, 2 if selected else 1)

    lines = word.split(" ")
    cx = x + CELL_W / 2
    cy = y + CELL_H / 2

    if len(lines) == 1:
        draw_text_centered(canvas, lines[0], cx, cy, text_colour, WORD_SCALE, thickness)
    else:
        draw_text_centered(canvas, lines[0], cx, cy - 10, text_colour, WORD_SCALE, thickness)
        draw_text_centered(canvas, lines[1], cx, cy + 11, text_colour, WORD_SCALE, thickness)


def move_selection(direction, current_index):
    """Move one cell in the direction looked. No wrap-around."""
    row = current_index // GRID_COLS
    column = current_index % GRID_COLS

    if direction == "LEFT":
        column = max(0, column - 1)

    elif direction == "RIGHT":
        column = min(GRID_COLS - 1, column + 1)

    elif direction == "UP":
        row = max(0, row - 1)

    elif direction == "DOWN":
        row = min(GRID_ROWS - 1, row + 1)

    return row * GRID_COLS + column


# -------------------- PERSON DATA --------------------

def create_person(person_id, center):
    return {
        "id": person_id,
        "center": center,
        "last_seen": time.time(),
        "matched": True,
        "left_ear": 0.3,
        "right_ear": 0.3,
        "ear_open": {"left": EAR_BASELINE_START, "right": EAR_BASELINE_START},
        "left_thr": EAR_BASELINE_START * EAR_CLOSE_RATIO,
        "right_thr": EAR_BASELINE_START * EAR_CLOSE_RATIO,
        "left_closed": False,
        "right_closed": False,
        "left_frames": 0,
        "right_frames": 0,
        "left_start": None,
        "right_start": None,
        "left_wink_possible": False,
        "right_wink_possible": False,
        "left_winks": 0,
        "right_winks": 0,
        "blinks": 0,
        "both_start": None,
        "last_blink": 0,
        "double_blink": False,
        "last_closed": 0,
        "timeline": [],          # list of (blink number, time)
        "offset": None,          # smoothed iris offset (horizontal, vertical)
        "gaze": "CENTER",
        "overlay_cache": {}      # smoothed eye outlines for drawing
    }


# -------------------- BLINK AND WINK DETECTION --------------------

def update_thresholds(person, left_ear, right_ear):
    """
    Learn how wide THIS person's eyes are when open, then set the
    'closed' threshold as a share of that. Looking down narrows the eye a
    little but stays far above a real blink, so it is no longer ignored.
    """
    ears = {"left": left_ear, "right": right_ear}

    for side in ("left", "right"):
        ear = min(ears[side], 0.42)
        base = person["ear_open"][side]

        if ear >= base:
            base = 0.7 * base + 0.3 * ear           # open wider: adapt fast
        elif ear > base * 0.75:
            base = 0.995 * base + 0.005 * ear       # drift slowly

        person["ear_open"][side] = base

        person[side + "_thr"] = float(np.clip(
            base * EAR_CLOSE_RATIO, EAR_MIN_THRESHOLD, EAR_MAX_THRESHOLD
        ))


def register_blink(person, now):
    person["blinks"] += 1
    person["timeline"].append((person["blinks"], now))
    person["timeline"] = person["timeline"][-30:]

    if person["last_blink"] and now - person["last_blink"] <= DOUBLE_BLINK_GAP:
        person["double_blink"] = True
        # Reset so the SAME blinks can never be paired again
        person["last_blink"] = 0
    else:
        person["last_blink"] = now


def update_eye_states(person, left_ear, right_ear, now):
    """'left' and 'right' mean the person's own left and right eye."""
    ears = {"left": left_ear, "right": right_ear}
    thr = {"left": person["left_thr"], "right": person["right_thr"]}
    new_closed = {}

    for side in ("left", "right"):
        low = ears[side] < thr[side]
        key = side + "_frames"
        person[key] = person[key] + 1 if low else 0
        new_closed[side] = person[key] >= CLOSED_FRAMES

    # Only a really closed eye counts (not a single noisy frame)
    if new_closed["left"] or new_closed["right"]:
        person["last_closed"] = now

    # ----- Winks: only ONE eye closes, the other stays clearly open -----
    for side, other in (("left", "right"), ("right", "left")):
        if new_closed[side] and not person[side + "_closed"]:
            person[side + "_start"] = now
            person[side + "_wink_possible"] = True

        if new_closed[side]:
            other_is_open = (
                not new_closed[other]
                and ears[other] > thr[other] + WINK_OPEN_MARGIN
            )

            if not other_is_open:
                person[side + "_wink_possible"] = False

        if not new_closed[side] and person[side + "_closed"]:
            start = person[side + "_start"]

            if person[side + "_wink_possible"] and start is not None:
                if WINK_MIN_TIME <= now - start <= WINK_MAX_TIME:
                    person[side + "_winks"] += 1

            person[side + "_start"] = None
            person[side + "_wink_possible"] = False

    person["left_closed"] = new_closed["left"]
    person["right_closed"] = new_closed["right"]

    # ----- Blinks: BOTH eyes close and open again -----
    both_closed = new_closed["left"] and new_closed["right"]

    if both_closed:
        if person["both_start"] is None:
            person["both_start"] = now

    elif person["both_start"] is not None:
        duration = now - person["both_start"]
        person["both_start"] = None

        if duration <= BLINK_MAX_TIME:
            register_blink(person, now)


# -------------------- GAZE ESTIMATION --------------------

def get_eye_offset(landmarks):
    """
    Where is the iris inside the eye, measured along the eye's own axis
    (so head tilt does not matter) and in units of eye width?
    Returns (horizontal, vertical). Horizontal: negative = looking toward
    the left of the screen. Vertical: negative = looking up.

    The vertical value also uses where the iris sits BETWEEN the eyelids,
    which reacts better to looking down than the eye corners alone.
    """
    offsets = []

    for iris_ids, corner_a, corner_b, upper_id, lower_id in EYE_GAZE_SETS:
        iris = get_points(landmarks, iris_ids, CAM_W, CAM_H).mean(axis=0)
        start = get_points(landmarks, [corner_a], CAM_W, CAM_H)[0]
        end = get_points(landmarks, [corner_b], CAM_W, CAM_H)[0]
        upper = get_points(landmarks, [upper_id], CAM_W, CAM_H)[0]
        lower = get_points(landmarks, [lower_id], CAM_W, CAM_H)[0]

        axis = end - start
        eye_width = float(np.linalg.norm(axis))

        if eye_width < 5:
            return None

        along = axis / eye_width
        across = np.array([-along[1], along[0]])     # points downward
        middle = (start + end) / 2.0

        shift_along = float(np.dot(iris - middle, along))
        shift_across = float(np.dot(iris - middle, across))

        upper_across = float(np.dot(upper - middle, across))
        lower_across = float(np.dot(lower - middle, across))
        opening = lower_across - upper_across

        if opening > 2.0:
            lid_ratio = (shift_across - upper_across) / opening - 0.5
        else:
            lid_ratio = 0.0

        offsets.append((
            shift_along / eye_width,
            shift_across / eye_width + VERT_LID_WEIGHT * lid_ratio
        ))

    return np.mean(offsets, axis=0)


def gaze_vector(offset, calib):
    """
    How far you are looking, as a multiple of the trigger distance.
    sx: -1 = enough to trigger LEFT, +1 = RIGHT
    sy: -1 = enough to trigger UP,   +1 = DOWN
    """
    if offset is None:
        return 0.0, 0.0

    dx = offset[0] - calib["cx"]
    dy = offset[1] - calib["cy"]

    nx = dx / (calib["right"] if dx > 0 else calib["left"])
    ny = dy / (calib["down"] if dy > 0 else calib["up"])

    return nx / GAZE_ZONE_X, ny / GAZE_ZONE_Y


def classify_gaze(offset, calib):
    sx, sy = gaze_vector(offset, calib)

    if max(abs(sx), abs(sy)) < 1.0:
        return "CENTER"

    if abs(sx) >= abs(sy):
        return "RIGHT" if sx > 0 else "LEFT"

    return "DOWN" if sy > 0 else "UP"


def build_calibration(data):
    """Returns (calibration, list of directions with too little movement)."""
    cx, cy = float(data["CENTER"][0]), float(data["CENTER"][1])

    ranges = {
        "left": cx - float(data["LEFT"][0]),
        "right": float(data["RIGHT"][0]) - cx,
        "up": cy - float(data["UP"][1]),
        "down": float(data["DOWN"][1]) - cy,
    }

    weak = [name for name, value in ranges.items() if value < CALIB_MIN_RANGE]

    calib = {"cx": cx, "cy": cy}

    for name, value in ranges.items():
        calib[name] = max(value, CALIB_MIN_RANGE)

    return calib, weak


# -------------------- NOTICES --------------------

notice = {"text": "", "colour": GREEN, "until": 0.0}


def set_notice(text, colour=GREEN, seconds=NOTICE_TIME):
    notice["text"] = text
    notice["colour"] = colour
    notice["until"] = time.time() + seconds


# -------------------- CAMERA SETUP --------------------

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=MAX_PEOPLE,
    refine_landmarks=True,          # needed for iris landmarks
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not camera.isOpened():
    print("Could not open webcam.")
    face_mesh.close()
    raise SystemExit

people = {}
next_person_id = 1
selected_person_id = None
last_controller_id = None

word_index = 0
message_words = []
running = True
debug_mode = False

# Gaze control state
gaze_candidate = "CENTER"
gaze_started = time.time()
gaze_last_move = 0.0

# Calibration state
calibration = dict(DEFAULT_CALIBRATION)
calibrated = False
calib_active = False
calib_step = 0
calib_step_start = 0.0
calib_samples = []
calib_data = {}

prev_now = time.time()


# -------------------- MAIN LOOP --------------------

while True:
    success, raw_frame = camera.read()

    if not success:
        print("Could not read from webcam.")
        break

    now = time.time()
    frame_dt = now - prev_now
    prev_now = now

    # Mirror preview, crop to 4:3, then make the small display copy
    frame = crop_to_camera_aspect(cv2.flip(raw_frame, 1))
    display = cv2.resize(frame, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)

    # -------------------- FACE DETECTION --------------------

    if running:
        results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        for person in people.values():
            person["matched"] = False

        if results.multi_face_landmarks:
            for face in results.multi_face_landmarks:
                landmarks = face.landmark

                face_x = [int(point.x * CAM_W) for point in landmarks]
                face_y = [int(point.y * CAM_H) for point in landmarks]

                center = (
                    (min(face_x) + max(face_x)) // 2,
                    (min(face_y) + max(face_y)) // 2
                )

                matched_id = None
                nearest_distance = TRACK_DISTANCE

                for person_id, person in people.items():
                    if person["matched"]:
                        continue

                    distance = np.linalg.norm(
                        np.array(center) - np.array(person["center"])
                    )

                    if (
                        distance < nearest_distance
                        and now - person["last_seen"] < TRACK_TIMEOUT
                    ):
                        nearest_distance = distance
                        matched_id = person_id

                if matched_id is None:
                    if len(people) >= MAX_PEOPLE:
                        continue

                    matched_id = next_person_id
                    next_person_id += 1
                    people[matched_id] = create_person(matched_id, center)

                person = people[matched_id]
                person["center"] = center
                person["last_seen"] = now
                person["matched"] = True

                # ----- Blinks and winks -----
                left_points = get_points(landmarks, USER_LEFT_EYE, CAM_W, CAM_H)
                right_points = get_points(landmarks, USER_RIGHT_EYE, CAM_W, CAM_H)

                left_ear = calculate_ear(left_points)
                right_ear = calculate_ear(right_points)

                person["left_ear"] = left_ear
                person["right_ear"] = right_ear

                update_thresholds(person, left_ear, right_ear)
                update_eye_states(person, left_ear, right_ear, now)

                # ----- Gaze (only measured while both eyes are open) -----
                eyes_open = (
                    left_ear >= person["left_thr"]
                    and right_ear >= person["right_thr"]
                )

                new_offset = get_eye_offset(landmarks)

                if new_offset is not None and eyes_open:
                    if person["offset"] is None:
                        person["offset"] = new_offset
                    else:
                        person["offset"] = (
                            (1 - GAZE_SMOOTHING) * person["offset"]
                            + GAZE_SMOOTHING * new_offset
                        )

                person["gaze"] = classify_gaze(person["offset"], calibration)

                # ----- Drawing on the camera image -----
                draw_eye_overlay(
                    display, landmarks,
                    [USER_LEFT_CONTOUR, USER_RIGHT_CONTOUR],
                    person["overlay_cache"]
                )

                is_controller = matched_id == selected_person_id
                label = f"PERSON {matched_id}" + ("  CONTROL" if is_controller else "")

                draw_text(
                    display, label,
                    (max(5, min(face_x)), max(22, min(face_y) - 12)),
                    CYAN_BRIGHT if is_controller else CYAN, 0.55
                )

                if debug_mode:
                    for point in np.vstack([left_points, right_points]):
                        cv2.circle(
                            display, (int(point[0]), int(point[1])),
                            2, AMBER, -1, cv2.LINE_AA
                        )

                    base_y = min(CAM_H - 8, max(face_y) + 18)

                    draw_text(
                        display,
                        f"EAR  L {left_ear:.2f}/{person['left_thr']:.2f}  R {right_ear:.2f}/{person['right_thr']:.2f}",
                        (max(5, min(face_x)), base_y), AMBER, 0.42
                    )

                    if person["offset"] is not None:
                        draw_text(
                            display,
                            f"IRIS  H {person['offset'][0]:+.3f}  V {person['offset'][1]:+.3f}",
                            (max(5, min(face_x)), min(CAM_H - 8, base_y + 18)),
                            AMBER, 0.42
                        )

        for person_id in list(people):
            if now - people[person_id]["last_seen"] > TRACK_TIMEOUT:
                del people[person_id]

        if selected_person_id not in people:
            selected_person_id = min(people) if people else None

    controller = people.get(selected_person_id)

    controller_busy = (
        controller is not None
        and now - controller["last_closed"] < BLINK_SETTLE
    )

    controller_closed = (
        controller is not None
        and (controller["left_closed"] or controller["right_closed"])
    )

    # Only the active controller may produce a double-blink selection
    for person in people.values():
        if not (running and not calib_active and person is controller):
            person["double_blink"] = False

    # -------------------- CALIBRATION --------------------

    if running and calib_active:
        if controller is None:
            # Face lost (for example when looking far to the side):
            # pause the timer instead of restarting the step
            calib_step_start += frame_dt
            calib_samples = []

        else:
            elapsed = now - calib_step_start

            # Record while the eyes are open (a lowered gaze is fine)
            if (
                elapsed >= CALIB_SETTLE
                and controller["offset"] is not None
                and not controller_closed
            ):
                calib_samples.append(np.array(controller["offset"]))

            if elapsed >= CALIB_SETTLE + CALIB_COLLECT:
                if len(calib_samples) >= CALIB_MIN_SAMPLES:
                    step_name = CALIB_STEPS[calib_step][0]
                    calib_data[step_name] = np.median(calib_samples, axis=0)
                    calib_step += 1

                    if calib_step >= len(CALIB_STEPS):
                        calibration, weak = build_calibration(calib_data)
                        calibrated = True
                        calib_active = False

                        if weak:
                            set_notice(
                                "Saved, but weak: " + "/".join(w.upper() for w in weak)
                                + " - look further, K to redo",
                                AMBER, 5.0
                            )
                        else:
                            set_notice("Calibration saved", GREEN, 2.5)

                        gaze_candidate = "CENTER"
                        gaze_started = now
                        gaze_last_move = 0.0
                else:
                    set_notice("Keep your eyes open and look at the dot", AMBER, 2.0)

                # Next step (or retry this one if too few samples)
                calib_samples = []
                calib_step_start = now

    # -------------------- EYE CONTROL --------------------

    if controller is not None and selected_person_id != last_controller_id:
        gaze_candidate = "CENTER"
        gaze_started = now
        gaze_last_move = 0.0

    last_controller_id = selected_person_id

    if running and not calib_active and controller is not None:
        gaze = controller["gaze"]

        if controller_busy:
            # Blinking: ignore the eyes, keep the current state
            gaze_started = now

        else:
            if gaze != gaze_candidate:
                gaze_candidate = gaze
                gaze_started = now

            if gaze == "CENTER":
                gaze_last_move = 0.0

            elif (
                now - gaze_started >= GAZE_DWELL
                and now - gaze_last_move >= GAZE_REPEAT
            ):
                # First move after a short look; keep looking to keep moving
                word_index = move_selection(gaze, word_index)
                gaze_last_move = now

        # Looking never selects anything. Only a double blink does.
        if controller["double_blink"]:
            message_words.append(WORDS[word_index])
            set_notice(f"ADDED: {WORDS[word_index]}", GREEN)
            controller["double_blink"] = False

    # -------------------- DASHBOARD --------------------

    canvas = np.full((CANVAS_H, CANVAS_W, 3), BG, dtype=np.uint8)

    # Header
    draw_text(canvas, "EYE CONTROLLED COMMUNICATION", (24, 34), CYAN_BRIGHT, 0.8, 2)
    draw_text(
        canvas, "REAL-TIME EYE TRACKING  |  ASSISTIVE WORD BOARD",
        (26, 56), GREY, 0.42
    )

    status = "MONITORING ACTIVE" if running else "MONITORING PAUSED"
    status_colour = GREEN if running else AMBER
    status_x = CANVAS_W - 30 - text_width(status, 0.45)

    cv2.circle(canvas, (status_x - 14, 30), 5, status_colour, -1, cv2.LINE_AA)
    draw_text(canvas, status, (status_x, 35), status_colour, 0.45)

    # ----- Camera panel -----
    px1, py1, px2, py2 = CAM_PANEL
    draw_panel(canvas, px1, py1, px2, py2)
    canvas[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W] = display

    if not running:
        draw_text_centered(
            canvas, "PAUSED", CAM_X + CAM_W // 2, CAM_Y + CAM_H // 2,
            AMBER, 1.1, 2
        )

    # Live gaze meter (shows how far you are looking)
    if controller is not None and not calib_active and running:
        meter_x, meter_y = gaze_vector(controller["offset"], calibration)
        draw_gaze_meter(canvas, meter_x, meter_y)

    # ----- Message panel (under the camera) -----
    my1, my2 = 582, 654
    draw_panel(canvas, px1, my1, px2, my2)

    draw_text(canvas, "YOUR MESSAGE", (px1 + 16, my1 + 22), CYAN, 0.4)

    count_text = f"{len(message_words)} word" + ("" if len(message_words) == 1 else "s")
    hint_text = "C = clear   BACKSPACE = delete last"
    right_text = f"{count_text}   |   {hint_text}"

    draw_text(
        canvas, right_text,
        (px2 - 16 - text_width(right_text, 0.38), my1 + 22), GREY, 0.38
    )

    if message_words:
        sentence = build_sentence(message_words)
        lines = wrap_text(sentence, 0.62, px2 - px1 - 32)
        shown = lines[-2:]

        if len(lines) > 2:
            shown[0] = "..." + shown[0]

        for number, line in enumerate(shown):
            draw_text(
                canvas, line,
                (px1 + 16, my1 + 44 + number * 22), WHITE, 0.62
            )
    else:
        draw_text(
            canvas, "Selected words appear here as a sentence",
            (px1 + 16, my1 + 48), GREY, 0.55
        )

    # ----- People panel -----
    people_y1, people_y2 = 72, 236
    draw_panel(canvas, RIGHT_X1, people_y1, RIGHT_X2, people_y2)

    draw_text(canvas, "PEOPLE", (RIGHT_X1 + 16, people_y1 + 24), CYAN_BRIGHT, 0.5)

    detected_text = f"{len(people)} / {MAX_PEOPLE} detected"
    draw_text(
        canvas, detected_text,
        (RIGHT_X2 - 16 - text_width(detected_text, 0.4), people_y1 + 23),
        GREY, 0.4
    )

    shown_people = sorted(people.keys())[:MAX_PEOPLE]

    if not shown_people:
        draw_text(
            canvas, "Waiting for a face...",
            (RIGHT_X1 + 16, people_y1 + 58), GREY, 0.45
        )

    for row, person_id in enumerate(shown_people):
        person = people[person_id]
        is_selected = person_id == selected_person_id

        row_y = people_y1 + 38 + row * 25

        rounded_box(
            canvas, RIGHT_X1 + 10, row_y, RIGHT_X2 - 10, row_y + 22,
            CARD_SELECTED if is_selected else CARD, 6
        )

        text_y = row_y + 16
        title_colour = CYAN_BRIGHT if is_selected else CYAN

        draw_text(canvas, f"PERSON {person_id}", (RIGHT_X1 + 22, text_y), title_colour, 0.42)
        draw_text(canvas, f"Blinks {person['blinks']}", (RIGHT_X1 + 128, text_y), WHITE, 0.4)
        draw_text(canvas, f"Left winks {person['left_winks']}", (RIGHT_X1 + 222, text_y), WHITE, 0.4)
        draw_text(canvas, f"Right winks {person['right_winks']}", (RIGHT_X1 + 352, text_y), WHITE, 0.4)

        if is_selected:
            draw_text(canvas, "CONTROL", (RIGHT_X2 - 82, text_y), CYAN_BRIGHT, 0.36)

    # ----- Word board panel -----
    board_y1, board_y2 = 246, 474
    draw_panel(canvas, RIGHT_X1, board_y1, RIGHT_X2, board_y2)

    draw_text(canvas, "WORD BOARD", (RIGHT_X1 + 16, board_y1 + 24), CYAN_BRIGHT, 0.5)
    draw_text(
        canvas, "Look to move (keep looking to repeat)  |  Blink twice to select",
        (RIGHT_X1 + 16, board_y1 + 44), GREY, 0.37
    )

    grid_width = GRID_COLS * CELL_W + (GRID_COLS - 1) * CELL_GAP
    grid_x = RIGHT_X1 + (RIGHT_X2 - RIGHT_X1 - grid_width) // 2
    grid_y = board_y1 + 56

    for index, word in enumerate(WORDS):
        row = index // GRID_COLS
        column = index % GRID_COLS

        draw_word_cell(
            canvas,
            grid_x + column * (CELL_W + CELL_GAP),
            grid_y + row * (CELL_H + CELL_GAP),
            word, index == word_index
        )

    # ----- Status panel -----
    stat_y1, stat_y2 = 484, 548
    draw_panel(canvas, RIGHT_X1, stat_y1, RIGHT_X2, stat_y2)

    gaze_text = controller["gaze"] if controller is not None else "NO FACE"

    draw_text(canvas, f"GAZE: {gaze_text}", (RIGHT_X1 + 16, stat_y1 + 26), CYAN_BRIGHT, 0.5)
    draw_text(canvas, f"HIGHLIGHT: {WORDS[word_index]}", (RIGHT_X1 + 200, stat_y1 + 26), WHITE, 0.5)

    if calib_active:
        draw_text(canvas, "CALIBRATING...", (RIGHT_X1 + 16, stat_y1 + 51), AMBER, 0.42)
    elif calibrated:
        draw_text(canvas, "CALIBRATED  (K to redo)", (RIGHT_X1 + 16, stat_y1 + 51), GREEN, 0.42)
    else:
        draw_text(canvas, "NOT CALIBRATED - press K", (RIGHT_X1 + 16, stat_y1 + 51), AMBER, 0.42)

    if now < notice["until"]:
        draw_text(canvas, notice["text"], (RIGHT_X1 + 250, stat_y1 + 51), notice["colour"], 0.45, 1)

    elif (
        controller is not None
        and controller["last_blink"]
        and now - controller["last_blink"] <= DOUBLE_BLINK_GAP
        and not calib_active
    ):
        draw_text(
            canvas, "1st blink - blink again to select",
            (RIGHT_X1 + 250, stat_y1 + 51), AMBER, 0.42
        )

    # ----- Blink timeline panel -----
    tl_y1, tl_y2 = 558, 644
    draw_panel(canvas, RIGHT_X1, tl_y1, RIGHT_X2, tl_y2)

    draw_text(canvas, "BLINK TIMELINE", (RIGHT_X1 + 16, tl_y1 + 22), CYAN, 0.4)

    if controller is not None:
        total_text = f"Total blinks: {controller['blinks']}"
        draw_text(
            canvas, total_text,
            (RIGHT_X2 - 16 - text_width(total_text, 0.4), tl_y1 + 22), GREY, 0.4
        )

        events = controller["timeline"][-6:]

        if not events:
            draw_text(canvas, "No blinks yet", (RIGHT_X1 + 16, tl_y1 + 56), GREY, 0.42)

        for slot, (number, stamp) in enumerate(events):
            chip_x = RIGHT_X1 + 48 + slot * 92
            chip_y = tl_y1 + 46
            latest = slot == len(events) - 1

            cv2.circle(
                canvas, (chip_x, chip_y), 15,
                CARD_SELECTED if latest else CARD, -1, cv2.LINE_AA
            )
            cv2.circle(
                canvas, (chip_x, chip_y), 15,
                CYAN_BRIGHT if latest else CARD_BORDER, 1, cv2.LINE_AA
            )

            draw_text_centered(
                canvas, str(number), chip_x, chip_y,
                CYAN_BRIGHT if latest else WHITE, 0.4
            )

            age = now - stamp
            age_text = f"{age:.1f}s ago" if age < 100 else ">99s ago"

            draw_text_centered(canvas, age_text, chip_x, tl_y1 + 76, GREY, 0.32)

    else:
        draw_text(canvas, "No blink data yet", (RIGHT_X1 + 16, tl_y1 + 56), GREY, 0.42)

    # ----- Footer -----
    if calib_active:
        draw_text(canvas, "CALIBRATING - press K to cancel", (24, CANVAS_H - 12), AMBER, 0.45)
    else:
        draw_text(
            canvas,
            "SPACE Pause   K Calibrate   R Reset   D Debug   BACKSPACE Delete last word   C Clear message   Q Quit",
            (24, CANVAS_H - 12), GREY, 0.42
        )

    # ----- Calibration overlay (instructions + look target) -----
    if calib_active:
        step_name, step_text = CALIB_STEPS[calib_step]
        elapsed = now - calib_step_start

        # Where the person should look
        targets = {
            "CENTER": (CANVAS_W // 2, CANVAS_H // 2),
            "LEFT": (18, CANVAS_H // 2),
            "RIGHT": (CANVAS_W - 18, CANVAS_H // 2),
            "UP": (CANVAS_W // 2, 18),
            "DOWN": (CANVAS_W // 2, CANVAS_H - 18),
        }

        dot_x, dot_y = targets[step_name]
        pulse = int(4 * (1 + np.sin(now * 6)))

        cv2.circle(canvas, (dot_x, dot_y), 12, AMBER, -1, cv2.LINE_AA)
        cv2.circle(canvas, (dot_x, dot_y), 18 + pulse, AMBER, 2, cv2.LINE_AA)

        label_width = text_width(step_name, 0.5, 2)

        label_positions = {
            "CENTER": (dot_x - label_width // 2, dot_y + 44),
            "LEFT": (dot_x + 30, dot_y + 6),
            "RIGHT": (dot_x - 30 - label_width, dot_y + 6),
            "UP": (dot_x - label_width // 2, dot_y + 44),
            "DOWN": (dot_x - label_width // 2, dot_y - 30),
        }

        draw_text(canvas, step_name, label_positions[step_name], AMBER, 0.5, 2)

        # Instruction banner at the bottom of the camera image
        bx1, by1 = CAM_X + 10, CAM_Y + CAM_H - 100
        bx2, by2 = CAM_X + CAM_W - 10, CAM_Y + CAM_H - 10

        rounded_box(canvas, bx1, by1, bx2, by2, CARD, 10)
        rounded_box(canvas, bx1, by1, bx2, by2, AMBER, 10, 1)

        draw_text(
            canvas, f"CALIBRATION  -  step {calib_step + 1} of {len(CALIB_STEPS)}",
            (bx1 + 16, by1 + 24), CYAN_BRIGHT, 0.55
        )

        if controller is None:
            draw_text(canvas, "Face not visible - turn back a little to the camera", (bx1 + 16, by1 + 50), AMBER, 0.5)
            progress = min(1.0, max(0.0, elapsed / CALIB_SETTLE))
            bar_colour = AMBER
        else:
            draw_text(canvas, step_text, (bx1 + 16, by1 + 50), WHITE, 0.5)

            if elapsed < CALIB_SETTLE:
                progress = elapsed / CALIB_SETTLE
                bar_colour = AMBER
            else:
                progress = min(1.0, (elapsed - CALIB_SETTLE) / CALIB_COLLECT)
                bar_colour = GREEN

        if controller_closed:
            draw_text(
                canvas, "Eyes look closed - open them a little wider",
                (bx1 + 16, by1 + 70), AMBER, 0.42
            )
        else:
            draw_text(
                canvas, "Keep your head still and move only your eyes.  K = cancel",
                (bx1 + 16, by1 + 70), GREY, 0.4
            )

        bar_x1, bar_x2, bar_y = bx1 + 16, bx2 - 16, by2 - 12
        cv2.line(canvas, (bar_x1, bar_y), (bar_x2, bar_y), CARD_BORDER, 4, cv2.LINE_AA)
        cv2.line(
            canvas, (bar_x1, bar_y),
            (int(bar_x1 + (bar_x2 - bar_x1) * progress), bar_y),
            bar_colour, 4, cv2.LINE_AA
        )

    cv2.imshow("Eye Controlled Communication", canvas)

    # -------------------- KEYBOARD CONTROLS --------------------

    key = cv2.waitKey(1) & 0xFF
    char = chr(key).lower() if 32 <= key < 127 else ""

    if char == "q":
        break

    elif char == " ":
        running = not running

    elif char == "d":
        debug_mode = not debug_mode

    elif char == "k":
        if calib_active:
            calib_active = False
            set_notice("Calibration cancelled", AMBER, 2.0)

        elif controller is None:
            set_notice("No face found - cannot calibrate", AMBER, 2.5)

        else:
            running = True
            calib_active = True
            calib_step = 0
            calib_step_start = time.time()
            calib_samples = []
            calib_data = {}
            gaze_last_move = 0.0

    elif char == "r":
        people.clear()
        selected_person_id = None
        word_index = 0
        message_words = []
        gaze_candidate = "CENTER"
        gaze_started = time.time()
        gaze_last_move = 0.0
        calib_active = False

    elif key in (8, 127):
        if message_words:
            message_words.pop()

    elif char == "c":
        message_words = []
        set_notice("Message cleared", CYAN_BRIGHT, 1.2)


# -------------------- CLEAN UP --------------------

camera.release()
face_mesh.close()
cv2.destroyAllWindows()

print("Eye Controlled Communication closed.")