import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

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

# Looking DOWN lowers the eyelids, which looks like a half-closed eye. While
# the gaze is down, "closed" needs a much lower EAR (a real blink goes far
# below it), and a closure during a downward look never counts as a blink.
EAR_CLOSE_RATIO_DOWN = 0.40
DOWN_EYELID_SY = 0.8        # vertical gaze value (1.0 = trigger) that counts as "clearly down"

# The "open eye" EAR is learned from the last few seconds: a high percentile
# ignores blinks (low values) and short wide-eye moments (rare high values).
EAR_HISTORY = 150           # samples (about 5 seconds)
EAR_OPEN_PERCENTILE = 75

WINK_MIN_TIME = 0.15        # shortest closure counted as a wink
WINK_MAX_TIME = 1.5         # longest closure counted as a wink
WINK_OPEN_MARGIN = 0.03     # the other eye must be clearly open
BLINK_MAX_TIME = 0.7        # longer closures are "resting", not a blink
DOUBLE_BLINK_GAP = 0.9      # max time between the two blinks
BLINK_SETTLE = 0.35         # gaze is ignored this long after eyes reopen
BLINK_SEQUENCE_GAP = 2.0    # a pause this long starts a new timeline (1, 2, ...)
TIMELINE_CLEAR = 6.0        # timeline empties after this long without blinks

# ---------- Gaze settings ----------
# All gaze values are "iris shift in eye widths" measured from the centre
# you calibrate. A direction triggers when the shift passes its TRIGGER
# distance, which is the LARGEST of:
#   - a share of the range you reached while calibrating (ZONE),
#   - NOISE_MULT x the jitter measured while you looked at the centre,
#   - MIN_TRIGGER (natural micro-movements of the eye).
GAZE_DWELL = 0.50           # look this long to make the first move
GAZE_REPEAT = 1.20          # keep looking: move again every X seconds
GAZE_REARM = 0.25           # centre must be steady this long before a new look counts
SELECT_AFTER_MOVE = 0.60    # a double blink right after a move is ignored
GAZE_ZONE_X = 0.40          # share of calibrated range = a sideways "look"
GAZE_ZONE_Y = 0.50          # share of calibrated range = an up/down "look"
GAZE_EXIT = 0.60            # once a direction is active, hold it until below this
GAZE_DOMINANCE = 1.4        # the main direction must beat the other axis by this much
GAZE_SMOOTHING = 0.3        # 0..1, higher = faster but noisier
NOISE_MULT = 4.0
MIN_TRIGGER = 0.015
RECENTER_TAU = 12.0         # seconds: the centre slowly follows small drift
RECENTER_LIMIT = 0.5        # ...but only while clearly inside the centre zone

# ---------- Calibration settings ----------
CALIB_SETTLE = 1.6          # seconds to move your eyes to the dot
CALIB_COLLECT = 1.2         # seconds recorded per step
CALIB_MIN_SAMPLES = 10      # valid (eyes open, face found) samples needed
CALIB_MAX_SPREAD = 0.02     # eyes must be still on the dot (std of samples)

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

# Only used for the debug display until you press K and calibrate.
# Gaze control is OFF until a calibration exists.
DEFAULT_CALIBRATION = {
    "cx": 0.0, "cy": 0.0,
    "trig_left": 0.05, "trig_right": 0.05,
    "trig_up": 0.03, "trig_down": 0.03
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

WINDOW_NAME = "Eye Controlled Communication"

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

# (iris landmarks, corner on image-left, corner on image-right)
EYE_GAZE_SETS = [
    ([468, 469, 470, 471, 472], 33, 133),
    ([473, 474, 475, 476, 477], 362, 263),
]


# -------------------- WINDOW --------------------

def fit_window():
    """Shrink the window to the screen so the bottom panels are not hidden by the taskbar."""
    scale = 1.0

    try:
        import ctypes
        screen_w = ctypes.windll.user32.GetSystemMetrics(0)
        screen_h = ctypes.windll.user32.GetSystemMetrics(1)
        scale = min(1.0, (screen_w - 20) / CANVAS_W, (screen_h - 140) / CANVAS_H)
    except Exception:
        pass                    # not Windows: keep full size

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, int(CANVAS_W * scale), int(CANVAS_H * scale))
    cv2.moveWindow(WINDOW_NAME, 0, 0)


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
        "ear_history": {
            "left": deque(maxlen=EAR_HISTORY),
            "right": deque(maxlen=EAR_HISTORY)
        },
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
        "looking_down": False,
        "timeline": [],          # list of (blink number, time)
        "offset": None,          # smoothed iris offset (horizontal, vertical)
        "fresh": False,          # True only if offset was updated THIS frame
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
    down = person["looking_down"]
    ratio = EAR_CLOSE_RATIO_DOWN if down else EAR_CLOSE_RATIO

    for side in ("left", "right"):
        history = person["ear_history"][side]

        # Learn only from "eyes at rest" frames, not from a downward look
        if not down or not history:
            history.append(min(ears[side], 0.42))

        if len(history) < 10:
            base = float(np.median(history))
        else:
            base = float(np.percentile(history, EAR_OPEN_PERCENTILE))

        person["ear_open"][side] = base

        person[side + "_thr"] = float(np.clip(
            base * ratio, EAR_MIN_THRESHOLD, EAR_MAX_THRESHOLD
        ))


def register_blink(person, now):
    person["blinks"] += 1

    # The timeline numbers blinks inside one sequence: a pause starts over at 1
    timeline = person["timeline"]

    if timeline and now - timeline[-1][1] > BLINK_SEQUENCE_GAP:
        timeline = []

    number = timeline[-1][0] + 1 if timeline else 1
    timeline.append((number, now))
    person["timeline"] = timeline[-6:]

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
    Returns (horizontal, vertical), averaged over both eyes.
    Horizontal: negative = looking toward the left of the screen.
    Vertical: negative = looking up.

    Both values are measured against the eye CORNERS only. Corners do not
    move when the eyelids do, so blinking, squinting or a lowered lid
    cannot fake a vertical movement.
    """
    offsets = []

    for iris_ids, corner_a, corner_b in EYE_GAZE_SETS:
        iris = get_points(landmarks, iris_ids, CAM_W, CAM_H).mean(axis=0)
        start = get_points(landmarks, [corner_a], CAM_W, CAM_H)[0]
        end = get_points(landmarks, [corner_b], CAM_W, CAM_H)[0]

        axis = end - start
        eye_width = float(np.linalg.norm(axis))

        if eye_width < 5:
            return None

        along = axis / eye_width
        across = np.array([-along[1], along[0]])     # points downward
        shift = iris - (start + end) / 2.0

        offsets.append((
            float(np.dot(shift, along)) / eye_width,
            float(np.dot(shift, across)) / eye_width
        ))

    return np.mean(offsets, axis=0)


def gaze_vector(offset, calib):
    """
    How far you are looking, as a multiple of the trigger distance.
    sx: -1 = enough to trigger LEFT, +1 = RIGHT
    sy: -1 = enough to trigger UP,   +1 = DOWN
    Both axes use the same unit, so they can be compared fairly.
    """
    if offset is None:
        return 0.0, 0.0

    dx = offset[0] - calib["cx"]
    dy = offset[1] - calib["cy"]

    sx = dx / calib["trig_right" if dx > 0 else "trig_left"]
    sy = dy / calib["trig_down" if dy > 0 else "trig_up"]

    return sx, sy


def classify_gaze(offset, calib, previous="CENTER"):
    sx, sy = gaze_vector(offset, calib)
    ax, ay = abs(sx), abs(sy)

    # Already looking somewhere: keep that direction until clearly back
    # near the centre (stops flickering between CENTER and a direction)
    if previous in ("LEFT", "RIGHT"):
        if ax >= GAZE_EXIT and ax >= ay and (sx > 0) == (previous == "RIGHT"):
            return previous

    elif previous in ("UP", "DOWN"):
        if ay >= GAZE_EXIT and ay >= ax and (sy > 0) == (previous == "DOWN"):
            return previous

    # Both axes inside their trigger distance = centre
    if max(ax, ay) < 1.0:
        return "CENTER"

    # A direction only counts when it clearly beats the other axis
    if ax >= ay * GAZE_DOMINANCE:
        return "RIGHT" if sx > 0 else "LEFT"

    if ay >= ax * GAZE_DOMINANCE:
        return "DOWN" if sy > 0 else "UP"

    return "CENTER"


def build_calibration(data, noise):
    """
    Returns (calibration, list of directions that are unreliable).
    noise = (horizontal, vertical) jitter measured while looking at the centre.
    """
    cx, cy = float(data["CENTER"][0]), float(data["CENTER"][1])

    ranges = {
        "left": cx - float(data["LEFT"][0]),
        "right": float(data["RIGHT"][0]) - cx,
        "up": cy - float(data["UP"][1]),
        "down": float(data["DOWN"][1]) - cy,
    }

    calib = {"cx": cx, "cy": cy}
    weak = []

    for name, reach in ranges.items():
        horizontal = name in ("left", "right")
        zone = GAZE_ZONE_X if horizontal else GAZE_ZONE_Y
        jitter = float(noise[0] if horizontal else noise[1])

        trigger = max(zone * reach, NOISE_MULT * jitter, MIN_TRIGGER)
        calib["trig_" + name] = trigger

        # Unreliable: the eyes barely moved (or moved the wrong way), or
        # the trigger distance is almost as far as the eyes ever went.
        if trigger > 0.85 * reach:
            weak.append(name)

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
last_move_at = 0.0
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
calib_noise = np.zeros(2)

prev_now = time.time()

set_notice("Gaze control starts after calibration", AMBER, 8.0)
fit_window()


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
            person["fresh"] = False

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

                # Use the previous frame's smoothed gaze to know if the eyes are down
                person["looking_down"] = bool(
                    calibrated
                    and person["offset"] is not None
                    and gaze_vector(person["offset"], calibration)[1] > DOWN_EYELID_SY
                )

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

                    person["fresh"] = True

                # Without a calibration there is no real centre, so the
                # gaze stays CENTER instead of guessing.
                if calibrated:
                    person["gaze"] = classify_gaze(
                        person["offset"], calibration, person["gaze"]
                    )
                else:
                    person["gaze"] = "CENTER"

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

    # Old blinks fade out of the timeline
    for person in people.values():
        if person["timeline"] and now - person["timeline"][-1][1] > TIMELINE_CLEAR:
            person["timeline"] = []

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

            # Record only FRESH values (face found, eyes open, offset updated
            # this frame) - never a frozen value from an earlier frame.
            if elapsed >= CALIB_SETTLE and controller["fresh"]:
                calib_samples.append(np.array(controller["offset"]))

            if elapsed >= CALIB_SETTLE + CALIB_COLLECT:
                samples = np.array(calib_samples)
                step_name = CALIB_STEPS[calib_step][0]

                if len(samples) < CALIB_MIN_SAMPLES:
                    set_notice("Keep your eyes open and look at the dot", AMBER, 2.0)

                elif samples.std(axis=0).max() > CALIB_MAX_SPREAD:
                    set_notice("Eyes were moving - hold still on the dot", AMBER, 2.0)

                else:
                    calib_data[step_name] = np.median(samples, axis=0)

                    if step_name == "CENTER":
                        # How much the iris jitters at rest: sets the dead zone
                        calib_noise = samples.std(axis=0)

                    calib_step += 1

                    if calib_step >= len(CALIB_STEPS):
                        calibration, weak = build_calibration(calib_data, calib_noise)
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

                # Next step (or retry this one)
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

        if calibrated:
            if controller_busy:
                # Blinking: ignore the eyes, keep the current state
                gaze_started = now

            else:
                if gaze != gaze_candidate:
                    gaze_candidate = gaze
                    gaze_started = now

                if gaze == "CENTER":
                    # Re-arm only after a steady centre, so a one-frame
                    # flicker cannot trigger extra moves
                    if now - gaze_started >= GAZE_REARM:
                        gaze_last_move = 0.0

                    # Resting gaze: let the centre follow slow drift
                    # (small head movements) so CENTER stays CENTER.
                    if controller["fresh"]:
                        sx, sy = gaze_vector(controller["offset"], calibration)

                        if max(abs(sx), abs(sy)) < RECENTER_LIMIT:
                            k = 1.0 - np.exp(-frame_dt / RECENTER_TAU)
                            calibration["cx"] += k * (controller["offset"][0] - calibration["cx"])
                            calibration["cy"] += k * (controller["offset"][1] - calibration["cy"])

                elif (
                    now - gaze_started >= GAZE_DWELL
                    and now - gaze_last_move >= GAZE_REPEAT
                ):
                    # First move after a short look; keep looking to keep moving
                    word_index = move_selection(gaze, word_index)
                    gaze_last_move = now
                    last_move_at = now

        # Looking never selects anything. Only a double blink does - unless
        # the highlight moved a moment ago (you may not have seen it yet).
        if controller["double_blink"]:
            controller["double_blink"] = False

            if not calibrated:
                set_notice("Press K to calibrate first", AMBER, 1.5)
            elif now - last_move_at < SELECT_AFTER_MOVE:
                set_notice("Highlight just moved - try again", AMBER, 1.5)
            else:
                message_words.append(WORDS[word_index])
                set_notice(f"ADDED: {WORDS[word_index]}", GREEN)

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
    if controller is not None and calibrated and not calib_active and running:
        meter_x, meter_y = gaze_vector(controller["offset"], calibration)
        draw_gaze_meter(canvas, meter_x, meter_y)

    # Debug panel: raw iris position -> calibrated value -> direction -> word
    if debug_mode and controller is not None and controller["offset"] is not None:
        raw = controller["offset"]
        dsx, dsy = gaze_vector(raw, calibration)

        debug_lines = [
            f"RAW     H {raw[0]:+.3f}  V {raw[1]:+.3f}",
            f"CENTRE  H {calibration['cx']:+.3f}  V {calibration['cy']:+.3f}",
            f"CALIB   H {dsx:+.2f}  V {dsy:+.2f}   (+-1 = trigger)",
            "TRIG    L {:.3f} R {:.3f} U {:.3f} D {:.3f}".format(
                calibration["trig_left"], calibration["trig_right"],
                calibration["trig_up"], calibration["trig_down"]
            ),
            f"GAZE {controller['gaze']}   WORD {WORDS[word_index]}",
        ]

        rounded_box(
            canvas, CAM_X + 8, CAM_Y + CAM_H - 104,
            CAM_X + 400, CAM_Y + CAM_H - 8, PANEL, 8
        )

        for number, line in enumerate(debug_lines):
            draw_text(
                canvas, line,
                (CAM_X + 18, CAM_Y + CAM_H - 86 + number * 17), AMBER, 0.42
            )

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

    if controller is None:
        gaze_text = "NO FACE"
    elif not calibrated:
        gaze_text = "PRESS K"
    else:
        gaze_text = controller["gaze"]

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
            idle_text = "No blinks yet" if controller["blinks"] == 0 else "No recent blinks"
            draw_text(canvas, idle_text, (RIGHT_X1 + 16, tl_y1 + 56), GREY, 0.42)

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

            # Fixed label: seconds since the previous blink of this sequence
            gap_text = "start" if slot == 0 else f"+{stamp - events[slot - 1][1]:.1f}s"

            draw_text_centered(canvas, gap_text, chip_x, tl_y1 + 76, GREY, 0.32)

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

        if debug_mode and controller is not None and controller["offset"] is not None:
            raw_text = f"H {controller['offset'][0]:+.3f}  V {controller['offset'][1]:+.3f}"
            draw_text(
                canvas, raw_text,
                (bx2 - 16 - text_width(raw_text, 0.42), by1 + 24), AMBER, 0.42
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

    cv2.imshow(WINDOW_NAME, canvas)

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