"""
Hand AR — Python
Requirements: pip install opencv-python mediapipe numpy
Run:          python hand_ar.py
"""

import cv2
import mediapipe as mp
import numpy as np
import random
import math
import time

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────
W, H        = 640, 480
MAX_HANDS   = 2
MAX_PART    = 150
FPS_SMOOTH  = 0.1

FINGER_COLORS = [
    (255, 110, 200),   # pink   – thumb
    (0,   255, 255),   # cyan   – index
    (255, 255,   0),   # yellow – middle
    (0,   255, 136),   # green  – ring
    (191,  95, 255),   # purple – pinky
]
PALM_COLOR    = (255, 136,   0)   # orange
WHITE         = (255, 255, 255)
BRIDGE_YELLOW = (0,   255, 255)   # note: OpenCV is BGR, converted below

# MediaPipe hand skeleton connections
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),          # thumb
    (0,5),(5,6),(6,7),(7,8),          # index
    (0,9),(9,10),(10,11),(11,12),     # middle
    (0,13),(13,14),(14,15),(15,16),   # ring
    (0,17),(17,18),(18,19),(19,20),   # pinky
    (5,9),(9,13),(13,17),(0,17),      # palm
]

FINGER_CONN_RANGES = [
    (range(1,  5),  0),
    (range(5,  9),  1),
    (range(9,  13), 2),
    (range(13, 17), 3),
    (range(17, 21), 4),
]

TIPS  = [4, 8, 12, 16, 20]
MIDS  = [3, 7, 11, 15, 19]
BASES = [2, 6, 10, 14, 18]


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS — colour + glow
# ─────────────────────────────────────────────────────────────────────────────

def rgb(r, g, b):
    """Convert RGB tuple → BGR for OpenCV."""
    return (b, g, r)


def glow_line(frame, p1, p2, color_rgb, thickness=2, glow_radius=3):
    """Draw a line with a neon glow effect (multiple passes, decreasing alpha)."""
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    bgr = rgb(*color_rgb)

    overlay = frame.copy()
    # Outer glow passes
    for r in range(glow_radius, 0, -1):
        alpha = 0.15 + (glow_radius - r) * 0.1
        cv2.line(overlay, (x1, y1), (x2, y2), bgr, thickness + r * 2)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        overlay = frame.copy()

    # Core line
    cv2.line(frame, (x1, y1), (x2, y2), bgr, thickness)


def glow_circle(frame, center, radius, color_rgb, thickness=-1):
    cx, cy = int(center[0]), int(center[1])
    bgr = rgb(*color_rgb)
    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), radius + 4, bgr, -1)
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
    cv2.circle(frame, (cx, cy), radius, bgr, thickness)


def draw_bezier(frame, p1, cp, p2, color_rgb, thickness=2, steps=40):
    """Draw a quadratic bezier curve with glow."""
    pts = []
    for i in range(steps + 1):
        t  = i / steps
        x  = (1-t)**2 * p1[0] + 2*(1-t)*t * cp[0] + t**2 * p2[0]
        y  = (1-t)**2 * p1[1] + 2*(1-t)*t * cp[1] + t**2 * p2[1]
        pts.append((int(x), int(y)))

    bgr = rgb(*color_rgb)
    overlay = frame.copy()
    for i in range(len(pts) - 1):
        cv2.line(overlay, pts[i], pts[i+1], bgr, thickness + 4)
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
    for i in range(len(pts) - 1):
        cv2.line(frame, pts[i], pts[i+1], bgr, thickness)

    return pts   # return for tick marks


# ─────────────────────────────────────────────────────────────────────────────
#  PARTICLES
# ─────────────────────────────────────────────────────────────────────────────

class Particle:
    def __init__(self, x, y):
        angle     = random.uniform(0, 2 * math.pi)
        speed     = random.uniform(0.5, 3.0)
        self.x    = float(x)
        self.y    = float(y)
        self.vx   = math.cos(angle) * speed
        self.vy   = math.sin(angle) * speed
        self.life = 1.0
        self.fade = random.uniform(0.04, 0.09)
        self.r    = random.uniform(1.0, 3.5)
        self.col  = random.choice(FINGER_COLORS)

    def update(self):
        self.x    += self.vx
        self.y    += self.vy
        self.vy   += 0.06          # gravity
        self.life -= self.fade
        self.r    *= 0.96

    def draw(self, frame):
        if self.life <= 0 or self.r < 0.3:
            return
        alpha  = max(self.life, 0)
        radius = max(int(self.r), 1)
        cx, cy = int(self.x), int(self.y)
        if not (0 <= cx < W and 0 <= cy < H):
            return
        overlay = frame.copy()
        cv2.circle(overlay, (cx, cy), radius + 3, rgb(*self.col), -1)
        cv2.addWeighted(overlay, alpha * 0.3, frame, 1 - alpha * 0.3, 0, frame)
        cv2.circle(frame, (cx, cy), radius, rgb(*self.col), -1)

    def dead(self):
        return self.life <= 0 or self.r < 0.3


# ─────────────────────────────────────────────────────────────────────────────
#  LANDMARK HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def lm_xy(lm, idx):
    """Return (x_px, y_px) for landmark index."""
    p = lm[idx]
    return (p.x * W, p.y * H)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def finger_up(lm, tip, base):
    return dist(lm_xy(lm, tip), lm_xy(lm, 0)) > dist(lm_xy(lm, base), lm_xy(lm, 0))


# ─────────────────────────────────────────────────────────────────────────────
#  GESTURE DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def detect_gesture(lm):
    f = {
        'thumb':  finger_up(lm, 4,  2),
        'index':  finger_up(lm, 8,  6),
        'middle': finger_up(lm, 12, 10),
        'ring':   finger_up(lm, 16, 14),
        'pinky':  finger_up(lm, 20, 18),
    }
    up = sum(f.values())
    pd = dist(lm_xy(lm, 4), lm_xy(lm, 8))

    if pd < 30:                                               return 'Pinch'
    if all(f.values()):                                       return 'Open Hand'
    if up == 0:                                               return 'Fist'
    if not f['thumb'] and f['index'] and f['middle'] \
       and not f['ring'] and not f['pinky']:                  return 'Peace'
    if f['thumb'] and not f['index'] and not f['middle'] \
       and not f['ring'] and not f['pinky']:                  return 'Thumbs Up'
    if not f['thumb'] and f['index'] and not f['middle'] \
       and not f['ring'] and not f['pinky']:                  return 'Pointing'
    if not f['thumb'] and f['index'] and not f['middle'] \
       and not f['ring'] and f['pinky']:                      return 'Rock'
    return f'{up} Fingers'


def get_spread(lm):
    wrist = lm_xy(lm, 0)
    avg   = sum(dist(lm_xy(lm, t), wrist) for t in TIPS) / 5
    return int(min(max((avg - 20) / 130, 0), 1) * 100)


# ─────────────────────────────────────────────────────────────────────────────
#  DRAW ONE HAND
# ─────────────────────────────────────────────────────────────────────────────

def draw_hand(frame, lm):
    # Skeleton lines
    for a, b in CONNECTIONS:
        color = PALM_COLOR
        for conn_range, fi in FINGER_CONN_RANGES:
            if a in conn_range:
                color = FINGER_COLORS[fi]
                break
        glow_line(frame, lm_xy(lm, a), lm_xy(lm, b), color, thickness=2)

    # Joint dots
    for i in range(21):
        glow_circle(frame, lm_xy(lm, i), 4 if i == 0 else 3, WHITE)

    # Fingertip pentagon
    tip_pts = [lm_xy(lm, t) for t in TIPS]
    for i in range(len(tip_pts)):
        glow_line(frame, tip_pts[i], tip_pts[(i+1) % len(tip_pts)], (0, 255, 255), thickness=1)

    # Cross diagonals inside pentagon
    cross_pairs = [(0,2),(1,3),(2,4),(0,3),(1,4)]
    for a, b in cross_pairs:
        glow_line(frame, tip_pts[a], tip_pts[b], (255, 110, 200), thickness=1)


# ─────────────────────────────────────────────────────────────────────────────
#  INTER-HAND BRIDGE
# ─────────────────────────────────────────────────────────────────────────────

bridge_tick = 0

def draw_bridge(frame, lmA, lmB, particles):
    global bridge_tick
    bridge_tick += 1

    wA = lm_xy(lmA, 0);  wB = lm_xy(lmB, 0)
    pA = lm_xy(lmA, 9);  pB = lm_xy(lmB, 9)

    # 1. Wrist-to-wrist
    glow_line(frame, wA, wB, PALM_COLOR, thickness=2)

    # 2. Fingertip-to-fingertip
    for i in range(5):
        glow_line(frame, lm_xy(lmA, TIPS[i]), lm_xy(lmB, TIPS[i]),
                  FINGER_COLORS[i], thickness=1)

    # 3. Cross connections (twist)
    cross = [(4,20),(8,16),(20,4),(16,8)]
    for a, b in cross:
        glow_line(frame, lm_xy(lmA, a), lm_xy(lmB, b), WHITE, thickness=1)

    # 4. Bezier twist curves
    dx   = pB[0] - pA[0]
    dy   = pB[1] - pA[1]
    d    = math.hypot(dx, dy) or 1
    nx   = -dy / d
    ny   =  dx / d
    bow  = max(d * 0.8, 80)
    mx_  = (pA[0] + pB[0]) / 2
    my_  = (pA[1] + pB[1]) / 2

    c1   = (mx_ + nx * bow, my_ + ny * bow)   # control pt – side 1
    c2   = (mx_ - nx * bow, my_ - ny * bow)   # control pt – side 2

    # Cyan curve
    cyan_pts = draw_bezier(frame, pA, c1, pB, (0, 255, 255), thickness=2)

    # Pink curve
    draw_bezier(frame, pA, c2, pB, (255, 110, 200), thickness=2)

    # Yellow wrist arc
    wcp = (
        (wA[0] + wB[0]) / 2 + nx * bow * 0.5,
        (wA[1] + wB[1]) / 2 + ny * bow * 0.5
    )
    draw_bezier(frame, wA, wcp, wB, (0, 220, 255), thickness=1, steps=30)

    # 5. Tick marks along cyan curve
    for i in range(2, len(cyan_pts) - 2, max(1, len(cyan_pts) // 9)):
        bx, by   = cyan_pts[i]
        nx_t     = cyan_pts[i+1][0] - cyan_pts[i-1][0]
        ny_t     = cyan_pts[i+1][1] - cyan_pts[i-1][1]
        tl       = math.hypot(nx_t, ny_t) or 1
        tk       = 12
        px1 = int(bx - (ny_t/tl)*tk);  py1 = int(by + (nx_t/tl)*tk)
        px2 = int(bx + (ny_t/tl)*tk);  py2 = int(by - (nx_t/tl)*tk)
        cv2.line(frame, (px1, py1), (px2, py2), rgb(0, 255, 255), 1)

    # 6. Particles along bridge
    if bridge_tick % 3 == 0 and len(particles) < MAX_PART:
        t  = random.random()
        bx = wA[0] + (wB[0] - wA[0]) * t
        by = wA[1] + (wB[1] - wA[1]) * t
        particles.append(Particle(bx, by))


# ─────────────────────────────────────────────────────────────────────────────
#  HUD
# ─────────────────────────────────────────────────────────────────────────────

def draw_hud(frame, num_hands, fps, gesture, spread):
    lines = [
        f'Hands  : {num_hands}',
        f'FPS    : {fps}',
        f'Gesture: {gesture}',
        f'Spread : {spread}%' if isinstance(spread, int) else f'Spread : {spread}',
    ]
    font  = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thick = 1
    x, y  = 14, 28

    for line in lines:
        # Glow
        cv2.putText(frame, line, (x, y), font, scale, (0, 200, 200), thick + 3, cv2.LINE_AA)
        # Core text
        cv2.putText(frame, line, (x, y), font, scale, (0, 255, 255), thick, cv2.LINE_AA)
        y += 22


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # MediaPipe setup
    mp_hands = mp.solutions.hands
    hands    = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_HANDS,
        model_complexity=0,           # 0 = lite, fastest
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return

    particles  = []
    fps_smooth = 0.0
    prev_time  = time.time()
    p_tick     = 0

    print("✅ Hand AR running — press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror frame (selfie view)
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (W, H))

        # ── FPS ───────────────────────────────────────────────────────────
        now        = time.time()
        fps_smooth = fps_smooth * (1 - FPS_SMOOTH) + (1 / max(now - prev_time, 1e-5)) * FPS_SMOOTH
        prev_time  = now
        fps        = int(fps_smooth)

        # ── Hand detection ────────────────────────────────────────────────
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results   = hands.process(rgb_frame)

        gesture = '—'
        spread  = '—'

        if results.multi_hand_landmarks:
            all_lm = results.multi_hand_landmarks

            for lm in all_lm:
                draw_hand(frame, lm.landmark)

                # Spawn 1 particle per hand every 2 frames
                p_tick += 1
                if p_tick % 2 == 0 and len(particles) < MAX_PART:
                    tip = lm.landmark[TIPS[random.randint(0, 4)]]
                    particles.append(Particle(tip.x * W, tip.y * H))

            gesture = detect_gesture(all_lm[0].landmark)
            spread  = get_spread(all_lm[0].landmark)

            if len(all_lm) == 2:
                draw_bridge(frame, all_lm[0].landmark, all_lm[1].landmark, particles)

        # ── Particles ─────────────────────────────────────────────────────
        for i in range(len(particles) - 1, -1, -1):
            particles[i].update()
            particles[i].draw(frame)
            if particles[i].dead():
                particles.pop(i)

        # ── HUD ───────────────────────────────────────────────────────────
        num_hands = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
        draw_hud(frame, num_hands, fps, gesture, spread)

        cv2.imshow('Hand AR  |  Press Q to quit', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("👋 Closed.")


if __name__ == '__main__':
    main()