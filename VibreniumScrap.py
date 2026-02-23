import time
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
import mss
from PIL import Image, ImageTk


# =========================================================
# Performance knobs
# =========================================================
UI_FPS = 30                     # ✅ ลดจาก 60 -> 30 ช่วยลดกระตุกมาก
UI_INTERVAL_MS = int(1000 / UI_FPS)

# วาด ring จุด ๆ (ถ้าอยากลื่นสุด ปิดได้โดยตั้ง False)
DEBUG_DRAW_RING = True
DEBUG_RING_STEP = 50            # ✅ เดิม 25 -> วาดน้อยลง (เบาขึ้น)


# =========================================================
# Detection / behavior tuning
# =========================================================
MIN_ARROW_AREA = 60
MAX_ARROW_AREA = 2500
DEDUP_MIN_DX = 18

BTN_H_SCALE = 1.25
BTN_W_SCALE = 1.00

# กลับหัวลูกศรทั้งหมด (ภาพ ↔ ของจริง)
INV_DIR = {"up": "down", "down": "up", "left": "right", "right": "left"}

# เงื่อนไข learn
MIN_BUTTONS_TO_LEARN = 3
STABLE_FRAMES_TO_LEARN = 3

# ✅ อ่านสี “รอบลูกศร” แบบวงแหวน
RING_OUTER = 10     # ขยายออกไปกี่ px
RING_INNER = 3      # เว้นจากลูกศรออกมากี่ px (กันกินขาว)
RING_MIN_VALID = 60 # อย่างน้อยต้องมีพิกเซล valid เท่านี้

# =========================================================
# ROI2 red/white cover detection tuning
# =========================================================
ROI2_MIN_RED_PX = 120         # อย่างน้อยต้องมีแดงเท่านี้ใน ROI2 ถึงจะถือว่า "มีแดงอยู่"
ROI2_MIN_WHITE_PX = 40        # อย่างน้อยต้องมีขาวเท่านี้ใน ROI2 ถึงจะถือว่า "มีขาวเข้ามา"
ROI2_TOUCH_PX = 35            # เกณฑ์ "ขาวชน/ทับแดง" (white dilate แตะ red) ต้องมากกว่านี้
ROI2_WHITE_DILATE = 3         # ขยายขาวกี่ px เพื่อเช็คการชน
ROI2_SPACE_COOLDOWN_S = 0.35  # กันส่ง space รัว (ใช้กับ cover red)


# =========================================================
# Precomputed kernels (สำคัญมากต่อความลื่น)
# =========================================================
K3 = np.ones((3, 3), np.uint8)
K_OUTER = np.ones((2 * RING_OUTER + 1, 2 * RING_OUTER + 1), np.uint8)
K_INNER = np.ones((2 * RING_INNER + 1, 2 * RING_INNER + 1), np.uint8)

def get_dilate_kernel(d):
    d = max(1, int(d))
    return np.ones((2 * d + 1, 2 * d + 1), np.uint8)

K_WHITE_DILATE = get_dilate_kernel(ROI2_WHITE_DILATE)


# =========================================================
# Masks
# =========================================================
def mask_white_arrow(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 0, 190), (180, 110, 255))

def mask_orange(hsv):
    return cv2.inRange(hsv, (7, 120, 90), (22, 255, 255))

def mask_red(hsv):
    r1 = cv2.inRange(hsv, (0, 120, 90), (6, 255, 255))
    r2 = cv2.inRange(hsv, (170, 120, 90), (179, 255, 255))
    return cv2.bitwise_or(r1, r2)

def mask_blue(hsv):
    return cv2.inRange(hsv, (85, 80, 80), (135, 255, 255))

def box_color_from_button(color):
    if color == "orange": return (0, 165, 255)
    if color == "red":    return (0, 0, 255)
    if color == "blue":   return (255, 120, 0)
    return (150, 150, 150)


# =========================================================
# ROI2: detect "white covers/touches red"
# =========================================================
def mask_white_general(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return (cv2.inRange(s, 0, 70) & cv2.inRange(v, 200, 255))

def detect_white_covering_red(bgr_roi2):
    if bgr_roi2 is None or bgr_roi2.size == 0:
        return False, {"red": 0, "white": 0, "touch": 0}

    hsv = cv2.cvtColor(bgr_roi2, cv2.COLOR_BGR2HSV)
    red = mask_red(hsv)
    white = mask_white_general(bgr_roi2)

    # ✅ ใช้ kernel ที่แคชไว้
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, K3, iterations=1)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, K3, iterations=1)

    red_cnt = int(np.count_nonzero(red))
    white_cnt = int(np.count_nonzero(white))

    if red_cnt < ROI2_MIN_RED_PX or white_cnt < ROI2_MIN_WHITE_PX:
        return False, {"red": red_cnt, "white": white_cnt, "touch": 0}

    white_d = cv2.dilate(white, K_WHITE_DILATE, iterations=1)
    touch = cv2.bitwise_and(red, white_d)
    touch_cnt = int(np.count_nonzero(touch))

    hit = (touch_cnt >= ROI2_TOUCH_PX)
    return hit, {"red": red_cnt, "white": white_cnt, "touch": touch_cnt}

def detect_red_present(bgr_roi2):
    if bgr_roi2 is None or bgr_roi2.size == 0:
        return False, 0

    hsv = cv2.cvtColor(bgr_roi2, cv2.COLOR_BGR2HSV)
    red = mask_red(hsv)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, K3, iterations=1)
    red_cnt = int(np.count_nonzero(red))
    return (red_cnt >= ROI2_MIN_RED_PX), red_cnt


# =========================================================
# Color detect around arrow (ring)
# =========================================================
def detect_color_around_arrow(frame_bgr, rect,
                              ring_outer=RING_OUTER,
                              ring_inner=RING_INNER,
                              min_valid_px=RING_MIN_VALID):
    x, y, w, h = rect
    crop = frame_bgr[y:y+h, x:x+w]
    if crop.size == 0:
        return None

    arrow = mask_white_arrow(crop)
    arrow = cv2.morphologyEx(arrow, cv2.MORPH_OPEN, K3, iterations=1)

    outer = cv2.dilate(arrow, K_OUTER, iterations=1)
    inner = cv2.dilate(arrow, K_INNER, iterations=1)
    ring = cv2.bitwise_and(outer, cv2.bitwise_not(inner))

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    _, sch, vch = cv2.split(hsv)

    color_ok = cv2.inRange(sch, 110, 255) & cv2.inRange(vch, 90, 255)
    ring = cv2.bitwise_and(ring, color_ok)

    valid_cnt = int(np.count_nonzero(ring))
    if valid_cnt < min_valid_px:
        return None

    o = mask_orange(hsv)
    r = mask_red(hsv)
    b = mask_blue(hsv)

    o_cnt = int(np.count_nonzero(cv2.bitwise_and(o, ring)))
    r_cnt = int(np.count_nonzero(cv2.bitwise_and(r, ring)))
    b_cnt = int(np.count_nonzero(cv2.bitwise_and(b, ring)))

    o_ratio = o_cnt / valid_cnt
    r_ratio = r_cnt / valid_cnt
    b_ratio = b_cnt / valid_cnt

    best_ratio, best_name = max(
        (o_ratio, "orange"),
        (r_ratio, "red"),
        (b_ratio, "blue"),
        key=lambda t: t[0]
    )
    return best_name if best_ratio >= 0.18 else None


# =========================================================
# Arrow tip / direction
# =========================================================
def find_tip_and_centroid(btn_bgr):
    mw = mask_white_arrow(btn_bgr)
    mw = cv2.morphologyEx(mw, cv2.MORPH_OPEN, K3, iterations=1)

    cnts, _ = cv2.findContours(mw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 50:
        return None, None

    M = cv2.moments(c)
    if M["m00"] == 0:
        return None, None

    cx = float(M["m10"] / M["m00"])
    cy = float(M["m01"] / M["m00"])

    pts = c.reshape(-1, 2).astype(np.float32)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    tip = pts[int(np.argmax(dx*dx + dy*dy))]

    centroid = (int(round(cx)), int(round(cy)))
    tip = (int(round(tip[0])), int(round(tip[1])))
    return centroid, tip

def arrow_direction_from_centroid_tip(centroid, tip):
    if centroid is None or tip is None:
        return None
    cx, cy = centroid
    tx, ty = tip
    dx = tx - cx
    dy = ty - cy
    if abs(dx) > abs(dy):
        return "right" if dx > 0 else "left"
    else:
        return "down" if dy > 0 else "up"


# =========================================================
# Build rects from detected arrow centers
# =========================================================
def build_button_rects_from_arrow_centers(frame_bgr):
    mw = mask_white_arrow(frame_bgr)
    mw = cv2.morphologyEx(mw, cv2.MORPH_OPEN, K3, iterations=1)

    cnts, _ = cv2.findContours(mw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    centers = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < MIN_ARROW_AREA or area > MAX_ARROW_AREA:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])
        centers.append((cx, cy))

    if not centers:
        return []

    centers.sort(key=lambda p: p[0])

    dedup = []
    for cx, cy in centers:
        if not dedup:
            dedup.append((cx, cy))
            continue
        px, py = dedup[-1]
        if abs(cx - px) < DEDUP_MIN_DX:
            dedup[-1] = ((px + cx) / 2.0, (py + cy) / 2.0)
        else:
            dedup.append((cx, cy))
    centers = dedup

    xs = [c[0] for c in centers]
    if len(xs) >= 2:
        diffs = [xs[i+1] - xs[i] for i in range(len(xs)-1)]
        step = float(np.median(diffs))
        step = max(35.0, min(step, 140.0))
    else:
        step = 60.0

    btn_w = int(step * BTN_W_SCALE)
    btn_h = int(step * BTN_H_SCALE)

    H, W = frame_bgr.shape[:2]
    rects = []
    for cx, cy in centers:
        x1 = int(round(cx - btn_w / 2))
        y1 = int(round(cy - btn_h / 2))
        x1 = max(0, min(W-1, x1))
        y1 = max(0, min(H-1, y1))
        x2 = max(0, min(W, x1 + btn_w))
        y2 = max(0, min(H, y1 + btn_h))
        rects.append((x1, y1, x2 - x1, y2 - y1))

    rects.sort(key=lambda r: r[0])

    fixed = []
    for r in rects:
        if not fixed:
            fixed.append(r)
            continue
        x, y, w, h = r
        px, py, pw, ph = fixed[-1]
        if x < px + pw:
            x = px + pw + 1
            if x + w > W:
                w = max(5, W - x)
        fixed.append((x, y, w, h))

    return fixed


# =========================================================
# Debug draw (optimized)
# =========================================================
def draw_debug(frame_bgr, learned_dirs=None):
    vis = frame_bgr.copy()
    rects = build_button_rects_from_arrow_centers(frame_bgr)

    for i, r in enumerate(rects):
        x, y, w, h = r
        btn = frame_bgr[y:y+h, x:x+w]

        color = detect_color_around_arrow(frame_bgr, r)
        col_bgr = box_color_from_button(color)

        # ✅ วาด ring แบบเบาขึ้น (sample น้อยลง)
        if DEBUG_DRAW_RING:
            arrow = mask_white_arrow(btn)
            arrow = cv2.morphologyEx(arrow, cv2.MORPH_OPEN, K3, iterations=1)

            outer = cv2.dilate(arrow, K_OUTER, iterations=1)
            inner = cv2.dilate(arrow, K_INNER, iterations=1)
            ring = cv2.bitwise_and(outer, cv2.bitwise_not(inner))

            ys, xs = np.where(ring > 0)
            if xs.size:
                step = max(20, int(DEBUG_RING_STEP))
                for px, py in zip(xs[::step], ys[::step]):
                    vis[y+py, x+px] = col_bgr

        centroid, tip = find_tip_and_centroid(btn)
        direction = None
        if centroid and tip:
            direction = arrow_direction_from_centroid_tip(centroid, tip)
            cv2.circle(vis, (x+centroid[0], y+centroid[1]), 4, (0, 255, 255), -1)
            cv2.circle(vis, (x+tip[0], y+tip[1]), 5, (0, 0, 255), -1)
            cv2.line(vis, (x+centroid[0], y+centroid[1]), (x+tip[0], y+tip[1]), (0, 0, 255), 2)

        learned = ""
        if learned_dirs is not None and i < len(learned_dirs) and learned_dirs[i] is not None:
            learned = f" -> {learned_dirs[i]}"

        label = f"{i}:{color or '??'} {direction or ''}{learned}".strip()
        cv2.putText(vis, label, (x, max(15, y-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 2, cv2.LINE_AA)

    return vis, rects


# =========================================================
# ROI selector (เดิม)
# =========================================================
class ROISelector(tk.Toplevel):
    def __init__(self, master, screenshot_bgr, on_done):
        super().__init__(master)
        self.title("Select ROI (ลากเม้าครอบ) - Enter ยืนยัน / Esc ยกเลิก")
        self.on_done = on_done

        self.full_bgr = screenshot_bgr
        self.full_h, self.full_w = self.full_bgr.shape[:2]

        max_w, max_h = 1200, 700
        self.scale = min(max_w / self.full_w, max_h / self.full_h, 1.0)
        disp_w = int(self.full_w * self.scale)
        disp_h = int(self.full_h * self.scale)

        disp = cv2.resize(self.full_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        disp_rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        self.img = ImageTk.PhotoImage(Image.fromarray(disp_rgb))

        self.canvas = tk.Canvas(self, width=disp_w, height=disp_h, highlightthickness=0)
        self.canvas.pack()
        self.canvas.create_image(0, 0, anchor="nw", image=self.img)

        self.rect_id = None
        self.p0 = None
        self.p1 = None

        self.canvas.bind("<ButtonPress-1>", self._down)
        self.canvas.bind("<B1-Motion>", self._move)
        self.canvas.bind("<ButtonRelease-1>", self._up)

        self.grab_set()
        self.focus_force()

        self.bind("<Return>", self._confirm)
        self.bind("<Escape>", self._cancel)
        self.canvas.bind("<Return>", self._confirm)
        self.canvas.bind("<Escape>", self._cancel)
        self.canvas.focus_set()

        btns = ttk.Frame(self)
        btns.pack(fill="x", padx=8, pady=8)
        ttk.Button(btns, text="Confirm ROI", command=self._confirm).pack(side="left")
        ttk.Button(btns, text="Cancel", command=self._cancel).pack(side="left", padx=6)

    def _down(self, e):
        self.p0 = (e.x, e.y)
        self.p1 = (e.x, e.y)
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="lime", width=2)

    def _move(self, e):
        if not self.p0 or not self.rect_id:
            return
        self.p1 = (e.x, e.y)
        self.canvas.coords(self.rect_id, self.p0[0], self.p0[1], self.p1[0], self.p1[1])

    def _up(self, e):
        self.p1 = (e.x, e.y)

    def _confirm(self, _=None):
        if not self.p0 or not self.p1:
            messagebox.showwarning("ROI", "ยังไม่ได้ลากเลือก ROI")
            return
        x0, y0 = self.p0
        x1, y1 = self.p1
        x0, x1 = sorted([x0, x1])
        y0, y1 = sorted([y0, y1])

        if (x1 - x0) < 10 or (y1 - y0) < 10:
            messagebox.showwarning("ROI", "ROI เล็กเกินไป")
            return

        left = int(round(x0 / self.scale))
        top = int(round(y0 / self.scale))
        width = int(round((x1 - x0) / self.scale))
        height = int(round((y1 - y0) / self.scale))

        self.on_done(dict(left=left, top=top, width=width, height=height))
        self.destroy()

    def _cancel(self, _=None):
        self.destroy()


# =========================================================
# Main UI (UI เดิม แต่ optimize tick)
# =========================================================
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Mini-game Preview UI (ROI1 arrows + ROI2 red cover detect)")
        self.geometry("1220x920")

        self.sct = mss.mss()
        self.monitor = self.sct.monitors[1]

        self.roi = dict(left=928, top=830, width=379, height=53)
        self.roi2 = dict(left=1238, top=797, width=29, height=21)

        self.running = False
        self._after_id = None
        self._tk_img = None
        self._tk_img2 = None

        self.learn_enabled = tk.BooleanVar(value=True)
        self.learned = False
        self.learned_dirs = []
        self.learned_colors = []

        self._ge3_streak = 0
        self._learned_time = None

        self.delay_var = tk.StringVar(value="0.25")
        self.space_delay_var = tk.StringVar(value="2.7")

        self.space_mode = tk.StringVar(value="timer")

        self._print_after_id = None
        self._print_seq = []
        self._print_colors = []
        self._print_i = 0

        self._space_after_id = None
        self._space_sent = False

        self._cover_prev = False
        self._last_cover_space_t = 0.0
        self._cover_debug = {"red": 0, "white": 0, "touch": 0}

        self._last_learn_red_cnt = 0
        self._last_learn_red_ok = False

        self._build_ui()

    def _get_delay_ms(self):
        try:
            s = float(self.delay_var.get().strip())
            s = max(0.01, min(s, 10.0))
        except Exception:
            s = 0.2
        return int(round(s * 1000))

    def _get_space_delay_ms(self):
        try:
            s = float(self.space_delay_var.get().strip())
            s = max(0.0, min(s, 30.0))
        except Exception:
            s = 2.1
        return int(round(s * 1000))

    def _ui_dir(self, i, d):
        if d is None:
            return None
        c = self.learned_colors[i] if i < len(self.learned_colors) else None
        if c == "red":
            return INV_DIR.get(d, d)
        return d

    def _cancel_print_job(self):
        if self._print_after_id is not None:
            try:
                self.after_cancel(self._print_after_id)
            except Exception:
                pass
        self._print_after_id = None
        self._print_seq = []
        self._print_colors = []
        self._print_i = 0

    def _cancel_space_job(self):
        if self._space_after_id is not None:
            try:
                self.after_cancel(self._space_after_id)
            except Exception:
                pass
        self._space_after_id = None

    def _send_space_once(self, reason="space"):
        if not (self.running and self.learned):
            return
        if self._space_sent:
            return

        self._space_sent = True
        print("space", flush=True)
        self.log.set(f"Sent SPACE ({reason}).")
        self.after(1000, lambda: self.clear_learned("auto-clear 1s after SPACE"))

    def _print_learned_slow(self):
        self._cancel_print_job()

        self._print_seq = list(self.learned_dirs)
        self._print_colors = list(self.learned_colors)
        self._print_i = 0
        delay_ms = self._get_delay_ms()

        def step():
            if (not self.running) or (not self.learned) or (self._print_i >= len(self._print_seq)):
                self._cancel_print_job()
                return

            d = self._print_seq[self._print_i]
            c = self._print_colors[self._print_i] if self._print_i < len(self._print_colors) else None

            if d is not None and c == "red":
                d = INV_DIR.get(d, d)

            if d is not None:
                print(d, flush=True)

            self._print_i += 1
            self._print_after_id = self.after(delay_ms, step)

        step()

    def _build_ui(self):
        top = ttk.Frame(self)
        top.pack(fill="x", padx=10, pady=10)

        roi_frame = ttk.LabelFrame(top, text="ROI1 (arrows) - manual")
        roi_frame.pack(side="left", padx=(0, 10), pady=5)

        self.left_var = tk.StringVar(value=str(self.roi["left"]))
        self.top_var = tk.StringVar(value=str(self.roi["top"]))
        self.w_var = tk.StringVar(value=str(self.roi["width"]))
        self.h_var = tk.StringVar(value=str(self.roi["height"]))

        def add_row(frame, row0, lbl, var, col):
            ttk.Label(frame, text=lbl).grid(row=row0, column=col, padx=4, pady=3, sticky="w")
            ttk.Entry(frame, textvariable=var, width=8).grid(row=row0+1, column=col, padx=4, pady=3)

        add_row(roi_frame, 0, "left", self.left_var, 0)
        add_row(roi_frame, 0, "top", self.top_var, 1)
        add_row(roi_frame, 0, "width", self.w_var, 2)
        add_row(roi_frame, 0, "height", self.h_var, 3)

        ttk.Button(roi_frame, text="Apply ROI1", command=self.apply_roi).grid(row=1, column=4, padx=6)
        ttk.Button(roi_frame, text="Select ROI1 (ลากเม้าครอบ)", command=self.select_roi).grid(row=0, column=4, padx=6, sticky="we")

        roi2_frame = ttk.LabelFrame(top, text="ROI2 (red/white) - manual")
        roi2_frame.pack(side="left", padx=(0, 10), pady=5)

        self.left2_var = tk.StringVar(value=str(self.roi2["left"]))
        self.top2_var = tk.StringVar(value=str(self.roi2["top"]))
        self.w2_var = tk.StringVar(value=str(self.roi2["width"]))
        self.h2_var = tk.StringVar(value=str(self.roi2["height"]))

        add_row(roi2_frame, 0, "left2", self.left2_var, 0)
        add_row(roi2_frame, 0, "top2", self.top2_var, 1)
        add_row(roi2_frame, 0, "width2", self.w2_var, 2)
        add_row(roi2_frame, 0, "height2", self.h2_var, 3)

        ttk.Button(roi2_frame, text="Apply ROI2", command=self.apply_roi2).grid(row=1, column=4, padx=6)
        ttk.Button(roi2_frame, text="Select ROI2 (ลากเม้าครอบ)", command=self.select_roi2).grid(row=0, column=4, padx=6, sticky="we")

        ctrl = ttk.LabelFrame(top, text="Controls")
        ctrl.pack(side="left", padx=(0, 10), pady=5)

        ttk.Button(ctrl, text="Start", command=self.start).grid(row=0, column=0, padx=6, pady=6)
        ttk.Button(ctrl, text="Stop", command=self.stop).grid(row=0, column=1, padx=6, pady=6)

        ttk.Checkbutton(ctrl, text="Auto LEARN (>=3 stable + red in ROI2)", variable=self.learn_enabled).grid(row=0, column=2, padx=10)

        self.status_lbl = ttk.Label(ctrl, text="Status: STOP")
        self.status_lbl.grid(row=0, column=3, padx=10)

        ttk.Label(ctrl, text="Send delay (s)").grid(row=1, column=0, padx=6, pady=(0, 6), sticky="e")
        ttk.Entry(ctrl, textvariable=self.delay_var, width=8).grid(row=1, column=1, padx=6, pady=(0, 6), sticky="w")

        ttk.Label(ctrl, text="Space delay (s)").grid(row=2, column=0, padx=6, pady=(0, 6), sticky="e")
        ttk.Entry(ctrl, textvariable=self.space_delay_var, width=8).grid(row=2, column=1, padx=6, pady=(0, 6), sticky="w")
        ttk.Label(ctrl, text="(Timer mode)").grid(row=2, column=2, padx=6, pady=(0, 6), sticky="w")

        ttk.Label(ctrl, text="Space mode").grid(row=3, column=0, padx=6, pady=(0, 6), sticky="e")
        mode = ttk.Combobox(ctrl, textvariable=self.space_mode, width=10, state="readonly",
                            values=["timer", "cover", "both"])
        mode.grid(row=3, column=1, padx=6, pady=(0, 6), sticky="w")
        ttk.Label(ctrl, text="timer/cover/both").grid(row=3, column=2, padx=6, pady=(0, 6), sticky="w")

        info = ttk.Frame(top)
        info.pack(side="right", padx=10)

        self.roi_lbl = ttk.Label(info, text=self._roi_text())
        self.roi_lbl.pack(anchor="e")

        self.roi2_lbl = ttk.Label(info, text=self._roi2_text())
        self.roi2_lbl.pack(anchor="e", pady=(4, 0))

        self.preview = ttk.Label(self)
        self.preview.pack(fill="both", expand=True, padx=10, pady=(10, 6))

        bottom = ttk.Frame(self)
        bottom.pack(fill="x", padx=10, pady=(0, 10))

        self.preview2 = ttk.Label(bottom)
        self.preview2.pack(side="left")

        self.roi2_stat = tk.StringVar(value="ROI2: red=0 white=0 touch=0")
        ttk.Label(bottom, textvariable=self.roi2_stat).pack(side="left", padx=10)

        self.log = tk.StringVar(value="Ready.")
        ttk.Label(self, textvariable=self.log).pack(pady=(0, 6))

        self.seq_text = tk.StringVar(value="Sequence: (not learned)")
        ttk.Label(self, textvariable=self.seq_text).pack(pady=(0, 10))

    def _roi_text(self):
        r = self.roi
        return f"ROI1 = left:{r['left']} top:{r['top']} width:{r['width']} height:{r['height']}"

    def _roi2_text(self):
        r = self.roi2
        return f"ROI2 = left:{r['left']} top:{r['top']} width:{r['width']} height:{r['height']}"

    def _set_roi_to_inputs(self):
        self.left_var.set(str(self.roi["left"]))
        self.top_var.set(str(self.roi["top"]))
        self.w_var.set(str(self.roi["width"]))
        self.h_var.set(str(self.roi["height"]))

    def _set_roi2_to_inputs(self):
        self.left2_var.set(str(self.roi2["left"]))
        self.top2_var.set(str(self.roi2["top"]))
        self.w2_var.set(str(self.roi2["width"]))
        self.h2_var.set(str(self.roi2["height"]))

    def _update_seq_text(self):
        if not self.learned or not self.learned_dirs:
            self.seq_text.set("Sequence: (not learned)")
            return
        parts = []
        for i, d in enumerate(self.learned_dirs):
            parts.append(f"{i}:{self._ui_dir(i, d) or '??'}")
        self.seq_text.set("Sequence: " + "  ".join(parts))

    def clear_learned(self, reason="clear"):
        self._cancel_print_job()
        self._cancel_space_job()
        self.learned = False
        self.learned_dirs = []
        self.learned_colors = []
        self._ge3_streak = 0
        self._learned_time = None

        self._space_sent = False
        self._cover_prev = False
        self._last_cover_space_t = 0.0

        self._update_seq_text()
        self.log.set(f"Cleared ({reason}).")

    def apply_roi(self):
        try:
            left = int(self.left_var.get())
            top = int(self.top_var.get())
            width = int(self.w_var.get())
            height = int(self.h_var.get())
            if width <= 5 or height <= 5:
                raise ValueError
            if left < 0 or top < 0:
                raise ValueError
        except Exception:
            messagebox.showerror("ROI1", "กรอก ROI1 ไม่ถูกต้อง (ต้องเป็นเลขจำนวนเต็ม และกว้าง/สูง > 5)")
            return

        self.roi = dict(left=left, top=top, width=width, height=height)
        self.roi_lbl.config(text=self._roi_text())
        self.clear_learned("ROI1 changed")

    def apply_roi2(self):
        try:
            left = int(self.left2_var.get())
            top = int(self.top2_var.get())
            width = int(self.w2_var.get())
            height = int(self.h2_var.get())
            if width <= 5 or height <= 5:
                raise ValueError
            if left < 0 or top < 0:
                raise ValueError
        except Exception:
            messagebox.showerror("ROI2", "กรอก ROI2 ไม่ถูกต้อง (ต้องเป็นเลขจำนวนเต็ม และกว้าง/สูง > 5)")
            return

        self.roi2 = dict(left=left, top=top, width=width, height=height)
        self.roi2_lbl.config(text=self._roi2_text())
        self.clear_learned("ROI2 changed")

    def select_roi(self):
        full = np.array(self.sct.grab(self.monitor))[:, :, :3]

        def on_done(new_roi):
            self.roi = new_roi
            self.roi_lbl.config(text=self._roi_text())
            self._set_roi_to_inputs()
            self.clear_learned("ROI1 changed")

        ROISelector(self, full, on_done)

    def select_roi2(self):
        full = np.array(self.sct.grab(self.monitor))[:, :, :3]

        def on_done(new_roi):
            self.roi2 = new_roi
            self.roi2_lbl.config(text=self._roi2_text())
            self._set_roi2_to_inputs()
            self.clear_learned("ROI2 changed")

        ROISelector(self, full, on_done)

    def start(self):
        if self.running:
            return
        self.running = True
        self.status_lbl.config(text="Status: RUN")
        self.clear_learned("start")
        self._tick()

    def stop(self):
        self.running = False
        self.status_lbl.config(text="Status: STOP")
        self._cancel_print_job()
        self._cancel_space_job()
        if self._after_id:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _do_learn_from_frame(self, frame_bgr, rects):
        dirs = []
        cols = []
        for r in rects:
            x, y, w, h = r
            btn = frame_bgr[y:y+h, x:x+w]

            color = detect_color_around_arrow(frame_bgr, r)
            cols.append(color)

            centroid, tip = find_tip_and_centroid(btn)
            d = arrow_direction_from_centroid_tip(centroid, tip)

            if d is not None:
                d = INV_DIR.get(d, d)

            dirs.append(d)

        self.learned_dirs = dirs
        self.learned_colors = cols
        self.learned = True
        self._learned_time = time.time()
        self._space_sent = False
        self._update_seq_text()

        self._print_learned_slow()

        self._cancel_space_job()
        mode = (self.space_mode.get() or "timer").strip().lower()

        if mode in ("timer", "both"):
            self._space_after_id = self.after(self._get_space_delay_ms(), lambda: self._send_space_once("timer"))

        self.log.set(
            f"Learned {len(dirs)} buttons. Mode={mode}. "
            f"(เมื่อส่ง SPACE แล้วจะ Clear ทันที)"
        )
        return True

    def _tick(self):
        if not self.running:
            return

        now = time.time()

        # ✅ grab ROI1
        r = self.roi
        try:
            frame = np.array(self.sct.grab(r))[:, :, :3]
        except Exception as e:
            self.stop()
            messagebox.showerror("Capture error", str(e))
            return

        # ✅ grab ROI2 "ครั้งเดียว" แล้วใช้ร่วมทุกอย่าง
        roi2_img = None
        try:
            roi2_img = np.array(self.sct.grab(self.roi2))[:, :, :3]
        except Exception:
            roi2_img = None

        rects = build_button_rects_from_arrow_centers(frame)

        # ---------------- LEARN gating ----------------
        if self.learn_enabled.get() and (not self.learned):
            red_ok, red_cnt = (False, 0)
            if roi2_img is not None:
                red_ok, red_cnt = detect_red_present(roi2_img)

            self._last_learn_red_ok = red_ok
            self._last_learn_red_cnt = red_cnt

            if len(rects) >= MIN_BUTTONS_TO_LEARN and red_ok:
                self._ge3_streak += 1
                self.log.set(
                    f"Ready to LEARN: buttons={len(rects)} redROI2={red_cnt} "
                    f"(stable {self._ge3_streak}/{STABLE_FRAMES_TO_LEARN})"
                )
                if self._ge3_streak >= STABLE_FRAMES_TO_LEARN:
                    self._do_learn_from_frame(frame, rects)
                    self._ge3_streak = 0
            else:
                self._ge3_streak = 0
                if len(rects) < MIN_BUTTONS_TO_LEARN and (not red_ok):
                    self.log.set(
                        f"Waiting: need >= {MIN_BUTTONS_TO_LEARN} buttons (now={len(rects)}) "
                        f"AND red in ROI2 (red={red_cnt}/{ROI2_MIN_RED_PX})"
                    )
                elif len(rects) < MIN_BUTTONS_TO_LEARN:
                    self.log.set(f"Waiting for >= {MIN_BUTTONS_TO_LEARN} buttons... (now={len(rects)})")
                else:
                    self.log.set(f"Waiting for red in ROI2... (red={red_cnt}/{ROI2_MIN_RED_PX})")

        # ---------------- cover-red mode check ----------------
        mode = (self.space_mode.get() or "timer").strip().lower()
        if self.learned and (not self._space_sent) and mode in ("cover", "both") and len(rects) >= MIN_BUTTONS_TO_LEARN:
            hit, dbg = detect_white_covering_red(roi2_img) if roi2_img is not None else (False, {"red": 0, "white": 0, "touch": 0})
            self._cover_debug = dbg
            self.roi2_stat.set(f"ROI2: red={dbg['red']} white={dbg['white']} touch={dbg['touch']}")

            if hit and (not self._cover_prev):
                if (now - self._last_cover_space_t) >= ROI2_SPACE_COOLDOWN_S:
                    self._last_cover_space_t = now
                    self._send_space_once("cover-red")
            self._cover_prev = hit
        else:
            self.roi2_stat.set(f"ROI2: red={self._cover_debug['red']} white={self._cover_debug['white']} touch={self._cover_debug['touch']}")

        # ---------------- draw ROI1 debug ----------------
        ui_dirs = [self._ui_dir(i, d) for i, d in enumerate(self.learned_dirs)] if self.learned else None
        vis, _ = draw_debug(frame, learned_dirs=ui_dirs)

        # ✅ แสดงภาพ (คงเดิม)
        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(vis_rgb)

        max_w, max_h = 1020, 600
        scale = min(max_w / img.width, max_h / img.height, 1.0)
        if scale < 1.0:
            img = img.resize((int(img.width * scale), int(img.height * scale)))

        self._tk_img = ImageTk.PhotoImage(img)
        self.preview.config(image=self._tk_img)

        # ✅ แสดง ROI2 preview จาก roi2_img ที่ grab มาแล้ว (ไม่ grab ซ้ำ)
        if roi2_img is not None:
            try:
                roi2_rgb = cv2.cvtColor(roi2_img, cv2.COLOR_BGR2RGB)
                img2 = Image.fromarray(roi2_rgb)
                max2w, max2h = 220, 140
                sc2 = min(max2w / img2.width, max2h / img2.height, 1.0)
                if sc2 < 1.0:
                    img2 = img2.resize((int(img2.width * sc2), int(img2.height * sc2)))
                self._tk_img2 = ImageTk.PhotoImage(img2)
                self.preview2.config(image=self._tk_img2)
            except Exception:
                pass

        # ✅ ลดอัตรา tick เป็น 30fps (ลื่น + ไม่หน่วง)
        self._after_id = self.after(UI_INTERVAL_MS, self._tick)


if __name__ == "__main__":
    App().mainloop()