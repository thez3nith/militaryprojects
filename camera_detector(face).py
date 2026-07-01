"""
TACTICAL FACE RECON SYSTEM (FRS-7) — Demo / Simulation
=========================================================
A webcam face detector styled as a sci-fi tactical HUD: animated lock-on
brackets, radar minimap, compass ribbon, CRT scanlines, distance/bearing
readouts, boot sequence, live on-screen toggle notifications, and a mission
debrief log on exit. Interface language switches between Azerbaijani
(default) and English.

This is a cosmetic demo built on OpenCV's Haar cascades — the "range",
"bearing", and "alert level" readouts are stylistic approximations for
visual flavor, not calibrated sensor measurements.

Requirements:
    pip install opencv-python numpy Pillow

Run:
    python face_detector_tactical.py [--camera 0] [--width 1280] [--height 720]

Controls (press H in-app for the full list):
    F  Fullscreen         N  Low-light enhance      E  Eye detection
    M  Smile detection    B  Privacy blur           G  Grayscale
    I  Invert colors      D  Motion overlay          C  Center reticle
    T  Cycle theme        U  Full tactical HUD/min   X  Glitch/static fx
    L  Language (AZ/EN)   +/- Sensitivity            S  Screenshot
    R  Record video       H  Toggle help             ESC  Exit
"""

import argparse
import csv
import math
import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# ============================================================
# Config / CLI
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(description="Tactical Face Recon System (demo)")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--out-dir", type=str, default="captures")
    p.add_argument("--focal-px", type=float, default=550.0,
                    help="Approximate focal length in px, for the cosmetic range estimate")
    p.add_argument("--lang", type=str, default="az", choices=["az", "en"],
                    help="Interface language on startup")
    return p.parse_args()


# Muted, "milspec" palette instead of full-saturation neon — reads calmer
# on screen and in recordings.
THEMES = {
    "phosphor": (70, 190, 110),
    "amber":    (25, 155, 205),
    "cyan":     (185, 165, 60),
    "crimson":  (55, 55, 175),
}
THEME_NAMES = list(THEMES.keys())

NATO = ["ALPHA","BRAVO","CHARLIE","DELTA","ECHO","FOXTROT","GOLF","HOTEL","INDIA",
        "JULIETT","KILO","LIMA","MIKE","NOVEMBER","OSCAR","PAPA","QUEBEC","ROMEO",
        "SIERRA","TANGO","UNIFORM","VICTOR","WHISKEY","XRAY","YANKEE","ZULU"]

KNOWN_FACE_WIDTH_CM = 14.0


def callsign(oid):
    return f"{NATO[(oid - 1) % 26]}-{oid:02d}"


# ============================================================
# Translations
# ============================================================
TR = {
    "az": {
        "title": "FRS-7 :: TAKTİKİ ÜZ TANIMA SİSTEMİ",
        "subtitle": "DEMO REJİMİ",
        "boot_lines": [
            "> SENSOR MASSİVİ İŞƏ SALINIR...",
            "> OPTİKA KALİBRLƏNİR...",
            "> TANIMA MODULLARI YÜKLƏNİR...",
            "> İZLƏMƏ ALT-SİSTEMİ BAĞLANIR...",
            "> FRS-7 HAZIRDIR",
        ],
        "boot_footer": "TAKTİKİ ÜZ TANIMA SİSTEMİ // FRS-7 // DEMO — ƏMƏLİYYAT SİSTEMİ DEYİL",
        "locked": "KİLİDLİ",
        "acquiring": "AXTARIŞ",
        "rng": "MSF",
        "brg": "İST",
        "t_plus": "MİSSİYA",
        "fps": "FPS",
        "contacts": "OBYEKT",
        "max": "MAKS",
        "shots": "ŞƏKİL",
        "recent": "SON OBYEKTLƏR",
        "radar": "RADAR",
        "alert_prefix": "SİQNAL",
        "alert_standby": "GÖZLƏMƏ",
        "alert_normal": "NORMAL",
        "alert_elevated": "YÜKSƏK",
        "alert_high": "KRİTİK",
        "modes_prefix": "REJİM",
        "help_title": "FRS-7 İDARƏETMƏ PANELİ",
        "help_lines": [
            "F   Tam ekran            N   Az işıq rejimi",
            "E   Göz tanıma           M   Gülüş tanıma",
            "B   Məxfilik bulanıqlığı  G   Boz şkala",
            "I   Rəng inversiyası     D   Hərəkət aşkarlama",
            "C   Mərkəz nişangahı     T   Mövzunu dəyiş",
            "U   Tam taktiki HUD      X   Glitch effekti",
            "L   Dil (AZ/EN)          +/-  Həssaslıq",
            "S   Şəkil çək            R   Video yazı",
            "H   Bu paneli aç/bağla   ESC  Çıxış",
        ],
        "rec": "YAZI",
        "help_hint": "[H] KÖMƏK",
        "toasts": {
            "low_light": "AZ İŞIQ REJİMİ",
            "eyes": "GÖZ TANIMA",
            "smile": "GÜLÜŞ TANIMA",
            "blur": "MƏXFİLİK BULANIQLIĞI",
            "grayscale": "BOZ ŞKALA",
            "invert": "RƏNG İNVERSİYASI",
            "motion": "HƏRƏKƏT AŞKARLAMA",
            "center": "MƏRKƏZ NİŞANGAHI",
            "tactical": "TAM TAKTİKİ HUD",
            "glitch": "GLİTCH EFFEKTİ",
            "theme": "MÖVZU",
            "fullscreen": "TAM EKRAN",
            "sensitivity": "HƏSSASLIQ",
            "screenshot": "ŞƏKİL YADDA SAXLANILDI",
            "recording_on": "VİDEO YAZI BAŞLADI",
            "recording_off": "VİDEO YAZI DAYANDIRILDI",
            "lang": "DİL",
            "on": "AÇIQ",
            "off": "BAĞLI",
        },
    },
    "en": {
        "title": "FRS-7 :: TACTICAL FACE RECON SYSTEM",
        "subtitle": "DEMO MODE",
        "boot_lines": [
            "> INITIALIZING SENSOR ARRAY...",
            "> CALIBRATING OPTICS...",
            "> LOADING RECOGNITION MODULES...",
            "> LINKING TRACKING SUBSYSTEM...",
            "> FRS-7 READY",
        ],
        "boot_footer": "TACTICAL FACE RECON SYSTEM // FRS-7 // DEMO — NOT AN OPERATIONAL SYSTEM",
        "locked": "LOCKED",
        "acquiring": "ACQUIRING",
        "rng": "RNG",
        "brg": "BRG",
        "t_plus": "MISSION",
        "fps": "FPS",
        "contacts": "CONTACTS",
        "max": "MAX",
        "shots": "SHOTS",
        "recent": "RECENT CONTACTS",
        "radar": "RADAR",
        "alert_prefix": "ALERT",
        "alert_standby": "STANDBY",
        "alert_normal": "NORMAL",
        "alert_elevated": "ELEVATED",
        "alert_high": "HIGH",
        "modes_prefix": "MODE",
        "help_title": "FRS-7 CONTROLS",
        "help_lines": [
            "F   Fullscreen           N   Low-light enhance",
            "E   Eye detection        M   Smile detection",
            "B   Privacy blur         G   Grayscale",
            "I   Invert colors        D   Motion overlay",
            "C   Center reticle       T   Cycle theme",
            "U   Full tactical HUD    X   Glitch/static fx",
            "L   Language (AZ/EN)     +/-  Sensitivity",
            "S   Screenshot           R   Record video",
            "H   Toggle this panel    ESC  Exit",
        ],
        "rec": "REC",
        "help_hint": "[H] HELP",
        "toasts": {
            "low_light": "LOW-LIGHT ENHANCE",
            "eyes": "EYE DETECTION",
            "smile": "SMILE DETECTION",
            "blur": "PRIVACY BLUR",
            "grayscale": "GRAYSCALE",
            "invert": "COLOR INVERT",
            "motion": "MOTION DETECTION",
            "center": "CENTER RETICLE",
            "tactical": "FULL TACTICAL HUD",
            "glitch": "GLITCH FX",
            "theme": "THEME",
            "fullscreen": "FULLSCREEN",
            "sensitivity": "SENSITIVITY",
            "screenshot": "SCREENSHOT SAVED",
            "recording_on": "RECORDING STARTED",
            "recording_off": "RECORDING STOPPED",
            "lang": "LANGUAGE",
            "on": "ON",
            "off": "OFF",
        },
    },
}


# ============================================================
# Centroid tracker (persistent IDs across frames)
# ============================================================
class CentroidTracker:
    def __init__(self, max_lost=15, max_distance=80):
        self.next_id = 1
        self.objects = {}
        self.boxes = {}
        self.lost = {}
        self.first_seen = {}
        self.max_lost = max_lost
        self.max_distance = max_distance

    def update(self, rects):
        input_centroids = [(x + w // 2, y + h // 2) for (x, y, w, h) in rects]
        new_ids = []

        if not input_centroids:
            for oid in list(self.lost.keys()):
                self.lost[oid] += 1
                if self.lost[oid] > self.max_lost:
                    self._deregister(oid)
            return self.boxes, new_ids

        if not self.objects:
            for c, r in zip(input_centroids, rects):
                new_ids.append(self._register(c, r))
            return self.boxes, new_ids

        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())
        D = np.zeros((len(object_centroids), len(input_centroids)))
        for i, oc in enumerate(object_centroids):
            for j, ic in enumerate(input_centroids):
                D[i, j] = np.hypot(oc[0] - ic[0], oc[1] - ic[1])

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]
        used_rows, used_cols = set(), set()
        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols or D[row, col] > self.max_distance:
                continue
            oid = object_ids[row]
            self.objects[oid] = input_centroids[col]
            self.boxes[oid] = rects[col]
            self.lost[oid] = 0
            used_rows.add(row)
            used_cols.add(col)

        for row in set(range(D.shape[0])) - used_rows:
            oid = object_ids[row]
            self.lost[oid] += 1
            if self.lost[oid] > self.max_lost:
                self._deregister(oid)

        for col in set(range(D.shape[1])) - used_cols:
            new_ids.append(self._register(input_centroids[col], rects[col]))

        return self.boxes, new_ids

    def _register(self, centroid, rect):
        oid = self.next_id
        self.objects[oid] = centroid
        self.boxes[oid] = rect
        self.lost[oid] = 0
        self.first_seen[oid] = time.time()
        self.next_id += 1
        return oid

    def _deregister(self, oid):
        self.objects.pop(oid, None)
        self.boxes.pop(oid, None)
        self.lost.pop(oid, None)
        self.first_seen.pop(oid, None)


# ============================================================
# Pure image / geometry helpers (no text — safe as free functions)
# ============================================================
def enhance_low_light(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return cv2.convertScaleAbs(frame, alpha=1.25, beta=20)


def pixelate_region(img, x, y, w, h, blocks=12):
    x, y = max(x, 0), max(y, 0)
    roi = img[y:y + h, x:x + w]
    if roi.size == 0:
        return
    small = cv2.resize(roi, (blocks, blocks), interpolation=cv2.INTER_LINEAR)
    roi[:] = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)


def lerp(a, b, t):
    return a + (b - a) * t


def draw_lock_brackets(img, x, y, w, h, color, progress, thickness=1):
    """progress: 0 (just acquired, wide) -> 1 (settled, tight). Calm single-color
    tightening animation instead of a flashy white strobe."""
    L = int(lerp(w * 0.55, w * 0.24, progress))
    pad = int(lerp(-10, 2, progress))
    x0, y0, x1, y1 = x - pad, y - pad, x + w + pad, y + h + pad
    segs = [
        ((x0, y0), (x0 + L, y0)), ((x0, y0), (x0, y0 + L)),
        ((x1, y0), (x1 - L, y0)), ((x1, y0), (x1, y0 + L)),
        ((x0, y1), (x0 + L, y1)), ((x0, y1), (x0, y1 - L)),
        ((x1, y1), (x1 - L, y1)), ((x1, y1), (x1, y1 - L)),
    ]
    for p1, p2 in segs:
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def draw_vignette(img, mask):
    return (img.astype(np.float32) * mask[..., None]).clip(0, 255).astype(np.uint8)


def make_vignette_mask(h, w, strength=0.45):
    y, x = np.ogrid[:h, :w]
    cx, cy = w / 2, h / 2
    dist = np.sqrt(((x - cx) / (w / 2)) ** 2 + ((y - cy) / (h / 2)) ** 2)
    mask = 1 - strength * np.clip(dist - 0.6, 0, 1)
    return mask.astype(np.float32)


def apply_scanlines(img, alpha=0.08):
    out = img.copy()
    out[1::3, :, :] = (out[1::3, :, :].astype(np.float32) * (1 - alpha)).astype(np.uint8)
    return out


def draw_scan_sweep(img, t, color, period=3.6):
    h, w = img.shape[:2]
    frac = (t % period) / period
    y = int(frac * h)
    overlay = img.copy()
    cv2.line(overlay, (0, y), (w, y), color, 1, cv2.LINE_AA)
    cv2.rectangle(overlay, (0, max(0, y - 14)), (w, y), color, -1)
    cv2.addWeighted(overlay, 0.06, img, 0.94, 0, img)


def draw_grid(img, color, step=80, alpha=0.05):
    h, w = img.shape[:2]
    overlay = img.copy()
    for gx in range(0, w, step):
        cv2.line(overlay, (gx, 0), (gx, h), color, 1)
    for gy in range(0, h, step):
        cv2.line(overlay, (0, gy), (w, gy), color, 1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def apply_glitch(img, prob=0.06):
    if np.random.rand() > prob:
        return img
    out = img.copy()
    h, w = out.shape[:2]
    for _ in range(np.random.randint(1, 3)):
        y = np.random.randint(0, h - 10)
        band_h = np.random.randint(3, 8)
        shift = np.random.randint(-20, 20)
        out[y:y + band_h] = np.roll(out[y:y + band_h], shift, axis=1)
    noise = np.random.randint(0, 22, (h, w, 1), dtype=np.uint8)
    out = cv2.add(out, np.repeat(noise, 3, axis=2))
    return out


def draw_corner_frame(img, color, margin=10, L=26, thickness=1):
    h, w = img.shape[:2]
    pts = [
        ((margin, margin), (margin + L, margin)), ((margin, margin), (margin, margin + L)),
        ((w - margin, margin), (w - margin - L, margin)), ((w - margin, margin), (w - margin, margin + L)),
        ((margin, h - margin), (margin + L, h - margin)), ((margin, h - margin), (margin, h - margin - L)),
        ((w - margin, h - margin), (w - margin - L, h - margin)), ((w - margin, h - margin), (w - margin, h - margin - L)),
    ]
    for p1, p2 in pts:
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def draw_reticle(img, color):
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.circle(img, (cx, cy), 30, color, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 2, color, -1)
    cv2.line(img, (cx - 48, cy), (cx - 36, cy), color, 1)
    cv2.line(img, (cx + 36, cy), (cx + 48, cy), color, 1)
    cv2.line(img, (cx, cy - 48), (cx, cy - 36), color, 1)
    cv2.line(img, (cx, cy + 36), (cx, cy + 48), color, 1)


# ============================================================
# Main app
# ============================================================
class TacticalFaceApp:
    def __init__(self, args):
        self.args = args
        for sub in ("screenshots", "recordings"):
            os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)

        self.cap = cv2.VideoCapture(args.camera)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera index {args.camera}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        cascades = cv2.data.haarcascades
        self.face_cascade = cv2.CascadeClassifier(cascades + "haarcascade_frontalface_default.xml")
        self.eye_cascade = cv2.CascadeClassifier(cascades + "haarcascade_eye.xml")
        self.smile_cascade = cv2.CascadeClassifier(cascades + "haarcascade_smile.xml")

        self.window = "FRS-7"
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)

        # language
        self.lang = args.lang if args.lang in TR else "az"

        # toggles
        self.fullscreen = False
        self.low_light = True
        self.show_eyes = False
        self.show_smile = False
        self.privacy_blur = False
        self.grayscale = False
        self.invert = False
        self.motion_overlay = False
        self.show_center = True
        self.show_help = False
        self.full_tactical = True
        self.glitch_fx = False
        self.theme_idx = 0

        self.min_neighbors = 5
        self.scale_factor = 1.1

        self.recording = False
        self.writer = None
        self.prev_gray_motion = None
        self._vignette_cache = None
        self._vignette_size = None

        self.tracker = CentroidTracker()
        self.fps_history = deque(maxlen=90)
        self.max_faces_seen = 0
        self.screenshot_count = 0
        self.session_start = time.time()
        self.boot_start = time.time()
        self.boot_duration = 2.2
        self.prev_time = time.time()
        self.fps = 0.0

        self.recent_thumbs = deque(maxlen=5)
        self.log_path = os.path.join(args.out_dir, "detection_log.csv")
        self._init_log()

        # text rendering (Unicode-safe via PIL) + toast notifications
        self.text_queue = []
        self.font_path = self._find_font()
        self.font_cache = {}
        self.notifications = deque(maxlen=6)

    # ---------------- setup helpers ----------------
    def _init_log(self):
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "id", "callsign", "bearing_deg", "range_cm_est"])

    def _log_contact(self, oid, bearing, dist_cm):
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([datetime.now().isoformat(), oid, callsign(oid),
                                     f"{bearing:.1f}", f"{dist_cm:.1f}"])

    def _find_font(self):
        """Locate a Unicode-capable TrueType font (needed for Azerbaijani
        characters like ə, ş, ğ, ı, ö, ü, ç — OpenCV's built-in Hershey fonts
        cannot render these)."""
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            "C:\\Windows\\Fonts\\arial.ttf",
            "C:\\Windows\\Fonts\\segoeui.ttf",
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return None

    @property
    def color(self):
        return THEMES[THEME_NAMES[self.theme_idx]]

    def T(self):
        return TR[self.lang]

    def vignette_mask(self, h, w):
        if self._vignette_size != (h, w):
            self._vignette_cache = make_vignette_mask(h, w)
            self._vignette_size = (h, w)
        return self._vignette_cache

    # ---------------- text / notifications ----------------
    def _get_font(self, scale):
        size = max(11, int(scale * 32))
        if size not in self.font_cache:
            try:
                self.font_cache[size] = ImageFont.truetype(self.font_path, size)
            except Exception:
                self.font_cache[size] = ImageFont.load_default()
        return self.font_cache[size]

    def qtext(self, img, text, org, color, scale=0.5, bg=True, align="left", panel=True):
        """Draw an (optional) background panel immediately with OpenCV, then
        queue the glyphs for a single batched Unicode-safe render pass."""
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x, y = org
        if align == "center":
            x -= tw // 2
        if bg and panel:
            cv2.rectangle(img, (x - 6, y - th - 7), (x + tw + 8, y + 5), (10, 10, 12), -1)
            cv2.rectangle(img, (x - 6, y - th - 7), (x + tw + 8, y + 5), color, 1, cv2.LINE_AA)
        self.text_queue.append((text, x, y - th - 3, color, scale))

    def flush_text(self, frame):
        if not self.text_queue:
            return frame
        if HAS_PIL and self.font_path:
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            for text, x, y, color, scale in self.text_queue:
                font = self._get_font(scale)
                b, g, r = color
                draw.text((x, y), text, font=font, fill=(r, g, b))
            frame[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        else:
            # Fallback without Pillow: renders fine for ASCII/English, but
            # Azerbaijani diacritics (ə ş ğ ı ö ü ç) will not display correctly.
            for text, x, y, color, scale in self.text_queue:
                cv2.putText(frame, text, (x, y + int(scale * 26)),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        self.text_queue.clear()
        return frame

    def notify(self, toast_key, val=None):
        toasts = self.T()["toasts"]
        label = toasts.get(toast_key, toast_key)
        text = label if val is None else f"{label}: {toasts['on'] if val else toasts['off']}"
        self.notify_text(text)

    def notify_text(self, text):
        self.notifications.append({"text": text, "time": time.time()})

    def draw_notifications(self, frame):
        now = time.time()
        life, fade = 2.6, 0.5
        self.notifications = deque(
            [n for n in self.notifications if now - n["time"] < life], maxlen=6
        )
        h, w = frame.shape[:2]
        y = 128
        for n in reversed(list(self.notifications)):
            age = now - n["time"]
            alpha = 1.0 if age < life - fade else max(0.0, (life - age) / fade)
            if alpha <= 0.02:
                continue
            base_color = self.color
            color = tuple(int(c * alpha + 8 * (1 - alpha)) for c in base_color)
            (tw, th), _ = cv2.getTextSize(n["text"], cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            x0 = w - tw - 56
            overlay = frame.copy()
            cv2.rectangle(overlay, (x0 - 12, y - 18), (w - 28, y + 6), (8, 8, 10), -1)
            cv2.addWeighted(overlay, 0.6 * alpha, frame, 1 - 0.6 * alpha, 0, frame)
            cv2.rectangle(frame, (x0 - 12, y - 18), (w - 28, y + 6), color, 1, cv2.LINE_AA)
            cv2.line(frame, (x0 - 12, y - 18), (x0 - 4, y - 18), color, 2)
            self.qtext(frame, n["text"], (x0, y), color, scale=0.48, panel=False)
            y += 30

    # ---------------- capture actions ----------------
    def toggle_recording(self, frame_size):
        if not self.recording:
            fname = datetime.now().strftime("rec_%Y%m%d_%H%M%S.mp4")
            path = os.path.join(self.args.out_dir, "recordings", fname)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(path, fourcc, 20.0, frame_size)
            self.recording = True
        else:
            self.recording = False
            if self.writer:
                self.writer.release()
                self.writer = None

    def take_screenshot(self, frame):
        fname = datetime.now().strftime("shot_%Y%m%d_%H%M%S.png")
        cv2.imwrite(os.path.join(self.args.out_dir, "screenshots", fname), frame)
        self.screenshot_count += 1

    # ---------------- main loop ----------------
    def run(self):
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)

                if self.low_light:
                    frame = enhance_low_light(frame)
                if self.grayscale:
                    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    frame = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
                if self.invert:
                    frame = cv2.bitwise_not(frame)

                elapsed_boot = time.time() - self.boot_start
                if elapsed_boot < self.boot_duration:
                    self._draw_boot(frame, elapsed_boot)
                    self.flush_text(frame)
                    cv2.imshow(self.window, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:
                        break
                    continue

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = list(self.face_cascade.detectMultiScale(
                    gray, scaleFactor=self.scale_factor,
                    minNeighbors=self.min_neighbors, minSize=(60, 60)))
                tracked, new_ids = self.tracker.update(faces)
                self.max_faces_seen = max(self.max_faces_seen, len(faces))

                if self.motion_overlay:
                    self._draw_motion(frame, gray)

                if self.full_tactical:
                    draw_grid(frame, self.color)

                contacts = self._draw_faces(frame, gray, tracked, new_ids)
                self._update_fps()

                if self.full_tactical:
                    h, w = frame.shape[:2]
                    draw_scan_sweep(frame, time.time() - self.session_start, self.color)
                    avg_bearing = sum(c[0] for c in contacts) / len(contacts) if contacts else 90.0
                    self.draw_compass(frame, w // 2 - 140, 30, 280, avg_bearing + 90)
                    self.draw_radar(frame, (w - 86, 100), 58, contacts, (time.time() * 70) % 360)
                    self.draw_alert_bar(frame, 30, 96, 150, min(len(faces), 3))

                if self.show_center:
                    draw_reticle(frame, self.color)

                self._draw_hud(frame, len(faces))
                self.draw_notifications(frame)

                if self.full_tactical:
                    frame = apply_scanlines(frame, alpha=0.08)
                    frame = draw_vignette(frame, self.vignette_mask(*frame.shape[:2]))
                    draw_corner_frame(frame, self.color)

                if self.glitch_fx:
                    frame = apply_glitch(frame)

                if self.show_help:
                    self._draw_help(frame)

                self.flush_text(frame)

                if self.recording and self.writer is not None:
                    self.writer.write(frame)
                    cv2.circle(frame, (frame.shape[1] - 30, 30), 6, (60, 60, 220), -1)

                cv2.imshow(self.window, frame)
                key = cv2.waitKey(1) & 0xFF
                if not self._handle_key(key, frame):
                    break
        finally:
            self._shutdown()

    # ---------------- drawing ----------------
    def _draw_boot(self, frame, elapsed):
        t = self.T()
        frame[:] = (frame * 0.22).astype(np.uint8)
        color = self.color
        h, w = frame.shape[:2]
        frac = elapsed / self.boot_duration
        lines = t["boot_lines"]
        n_show = min(len(lines), int(frac * (len(lines) + 1)) + 1)
        y0 = h // 2 - 80
        for i in range(n_show):
            self.qtext(frame, lines[i], (w // 2 - 210, y0 + i * 30), color, scale=0.55, bg=False)
        bar_w = 420
        cv2.rectangle(frame, (w // 2 - bar_w // 2, y0 + 170), (w // 2 + bar_w // 2, y0 + 188), color, 1, cv2.LINE_AA)
        fill = int(bar_w * min(frac, 1.0))
        cv2.rectangle(frame, (w // 2 - bar_w // 2, y0 + 170), (w // 2 - bar_w // 2 + fill, y0 + 188), color, -1)
        self.qtext(frame, t["boot_footer"], (w // 2, y0 + 216), color, scale=0.42, bg=False, align="center")

    def _draw_faces(self, frame, gray, tracked, new_ids):
        t = self.T()
        color = self.color
        h, w = frame.shape[:2]
        contacts = []
        for oid, (x, y, fw, fh) in tracked.items():
            first_seen = self.tracker.first_seen.get(oid, time.time())
            age = time.time() - first_seen
            progress = min(age / 0.4, 1.0)

            dx = (x + fw / 2) - w / 2
            bearing = 90 + (dx / (w / 2)) * 45
            dist_cm = (KNOWN_FACE_WIDTH_CM * self.args.focal_px) / max(fw, 1)
            contacts.append((bearing, dist_cm / 300.0))

            if oid in new_ids:
                self._log_contact(oid, bearing, dist_cm)
                crop = frame[max(y, 0):y + fh, max(x, 0):x + fw]
                if crop.size:
                    self.recent_thumbs.appendleft(cv2.resize(crop, (52, 52)))

            if self.privacy_blur:
                pixelate_region(frame, x, y, fw, fh)
                cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 1)
                continue

            draw_lock_brackets(frame, x, y, fw, fh, color, progress)
            tag = t["locked"] if progress >= 1.0 else t["acquiring"]
            self.qtext(frame, f"{callsign(oid)} [{tag}]", (x, y - 30), color, scale=0.46)
            self.qtext(frame, f"{t['rng']} {dist_cm/100:.1f}m  {t['brg']} {bearing:.0f}°",
                       (x, y - 10), color, scale=0.42)
            cv2.drawMarker(frame, (x + fw // 2, y + fh // 2), color, cv2.MARKER_CROSS, 12, 1)

            roi_gray = gray[y:y + fh, x:x + fw]
            roi_color = frame[y:y + fh, x:x + fw]
            if self.show_eyes and roi_gray.size:
                for (ex, ey, ew, eh) in self.eye_cascade.detectMultiScale(roi_gray, minNeighbors=8):
                    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (200, 140, 60), 1)
            if self.show_smile and roi_gray.size:
                lower = roi_gray[fh // 2:, :]
                for (sx, sy, sw, sh) in self.smile_cascade.detectMultiScale(lower, scaleFactor=1.7, minNeighbors=22):
                    cv2.rectangle(roi_color, (sx, sy + fh // 2), (sx + sw, sy + sh + fh // 2), (60, 190, 210), 1)
        return contacts

    def _draw_motion(self, frame, gray):
        blurred = cv2.GaussianBlur(gray, (21, 21), 0)
        if self.prev_gray_motion is None:
            self.prev_gray_motion = blurred
            return
        delta = cv2.absdiff(self.prev_gray_motion, blurred)
        thresh = cv2.dilate(cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)[1], None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < 900:
                continue
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (30, 130, 210), 1)

    def _update_fps(self):
        now = time.time()
        inst = 1 / max(now - self.prev_time, 1e-6)
        self.fps = self.fps * 0.9 + inst * 0.1 if self.fps else inst
        self.prev_time = now
        self.fps_history.append(self.fps)

    def draw_compass(self, frame, x0, y0, w, heading_deg):
        color = self.color
        cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + 20), (8, 8, 10), -1)
        cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + 20), color, 1, cv2.LINE_AA)
        span = 90
        for tick in range(-span, span + 1, 15):
            deg = (heading_deg + tick) % 360
            px = int(x0 + w / 2 + tick * (w / (2 * span)))
            cv2.line(frame, (px, y0 + 13), (px, y0 + 20), color, 1)
            if tick % 30 == 0:
                self.qtext(frame, f"{int(deg):03d}", (px - 10, y0 + 12), color, scale=0.36, bg=False)
        cv2.drawMarker(frame, (x0 + w // 2, y0 + 3), color, cv2.MARKER_TRIANGLE_DOWN, 8, 2)

    def draw_radar(self, frame, origin, radius, contacts, sweep_deg):
        t = self.T()
        color = self.color
        ox, oy = origin
        overlay = frame.copy()
        cv2.circle(overlay, (ox, oy), radius, color, 1, cv2.LINE_AA)
        cv2.circle(overlay, (ox, oy), radius * 2 // 3, color, 1, cv2.LINE_AA)
        cv2.circle(overlay, (ox, oy), radius // 3, color, 1, cv2.LINE_AA)
        cv2.line(overlay, (ox - radius, oy), (ox + radius, oy), color, 1)
        cv2.line(overlay, (ox, oy - radius), (ox, oy + radius), color, 1)

        sx = int(ox + radius * math.cos(math.radians(sweep_deg)))
        sy = int(oy + radius * math.sin(math.radians(sweep_deg)))
        cv2.line(overlay, (ox, oy), (sx, sy), color, 1)

        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        for bearing_deg, dist_norm in contacts:
            r = min(dist_norm, 1.0) * radius
            ang = math.radians(bearing_deg - 90)
            px = int(ox + r * math.cos(ang))
            py = int(oy + r * math.sin(ang))
            cv2.circle(frame, (px, py), 3, color, -1)

        self.qtext(frame, t["radar"], (ox - radius, oy - radius - 10), color, scale=0.4, bg=False)

    def draw_alert_bar(self, frame, x0, y0, w, level):
        t = self.T()
        level = min(level, 3)
        labels = ["alert_standby", "alert_normal", "alert_elevated", "alert_high"]
        colors = [(90, 90, 90), self.color, (30, 150, 220), (55, 55, 210)]
        seg_w = (w - 12) // 4
        for i in range(4):
            c = (48, 48, 50)
            if i <= level:
                c = colors[level]
            x = x0 + i * (seg_w + 4)
            cv2.rectangle(frame, (x, y0), (x + seg_w, y0 + 6), c, -1)
        label_color = colors[level] if level >= 2 else self.color
        self.qtext(frame, f"{t['alert_prefix']}: {t[labels[level]]}", (x0, y0 + 24),
                   label_color, scale=0.42, bg=False)

    def _draw_hud(self, frame, face_count):
        t = self.T()
        color = self.color
        h, w = frame.shape[:2]

        # single grouped top-left status panel instead of many separate boxes
        panel_w, panel_h = 300, 96
        overlay = frame.copy()
        cv2.rectangle(overlay, (16, 12), (16 + panel_w, 12 + panel_h), (8, 8, 10), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        cv2.rectangle(frame, (16, 12), (16 + panel_w, 12 + panel_h), color, 1, cv2.LINE_AA)

        self.qtext(frame, t["title"], (28, 34), color, scale=0.5, panel=False)
        self.qtext(frame, t["subtitle"], (28 + 0, 34), color, scale=0.5, panel=False) if False else None

        mission_t = time.time() - self.session_start
        mm, ss = divmod(int(mission_t), 60)
        self.qtext(frame, f"{t['t_plus']} {mm:02d}:{ss:02d}   {t['fps']} {self.fps:.1f}",
                   (28, 58), color, scale=0.42, panel=False)
        self.qtext(frame, f"{t['contacts']} {face_count}  {t['max']} {self.max_faces_seen}  {t['shots']} {self.screenshot_count}",
                   (28, 78), color, scale=0.4, panel=False)

        modes_on = []
        if self.low_light: modes_on.append("LL")
        if self.show_eyes: modes_on.append("EYE")
        if self.show_smile: modes_on.append("SML")
        if self.privacy_blur: modes_on.append("BLR")
        modes_txt = f"{t['modes_prefix']}: {'/'.join(modes_on) if modes_on else '—'}  SENS {self.min_neighbors}  {self.lang.upper()}"
        self.qtext(frame, modes_txt, (28, 98), color, scale=0.38, panel=False)

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.qtext(frame, now_str, (20, h - 18), color, scale=0.42, bg=False)
        self.qtext(frame, t["help_hint"], (w - 130, h - 18), color, scale=0.42, bg=False)

        if self.recording:
            self.qtext(frame, f"● {t['rec']}", (w - 90, 34), (55, 55, 210), scale=0.5, bg=False)

        # recent contact thumbnails
        if self.recent_thumbs:
            self.qtext(frame, t["recent"], (20, h - 138), color, scale=0.38, bg=False)
            for i, thumb in enumerate(self.recent_thumbs):
                tx = 20 + i * 58
                ty = h - 122
                frame[ty:ty + 52, tx:tx + 52] = thumb
                cv2.rectangle(frame, (tx, ty), (tx + 52, ty + 52), color, 1)

    def _draw_help(self, frame):
        t = self.T()
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (w // 2 - 280, h // 2 - 220), (w // 2 + 280, h // 2 + 200), (8, 8, 10), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
        cv2.rectangle(frame, (w // 2 - 280, h // 2 - 220), (w // 2 + 280, h // 2 + 200), self.color, 1, cv2.LINE_AA)
        self.qtext(frame, t["help_title"], (w // 2, h // 2 - 190), self.color, scale=0.62, bg=False, align="center")
        y0 = h // 2 - 150
        for i, line in enumerate(t["help_lines"]):
            self.qtext(frame, line, (w // 2 - 250, y0 + i * 34), self.color, scale=0.42, bg=False)

    # ---------------- input ----------------
    def _handle_key(self, key, frame):
        if key == 27:
            return False

        toggle_map = {
            ord('n'): ("low_light", "low_light"),
            ord('e'): ("show_eyes", "eyes"),
            ord('m'): ("show_smile", "smile"),
            ord('b'): ("privacy_blur", "blur"),
            ord('g'): ("grayscale", "grayscale"),
            ord('i'): ("invert", "invert"),
            ord('d'): ("motion_overlay", "motion"),
            ord('c'): ("show_center", "center"),
            ord('u'): ("full_tactical", "tactical"),
            ord('x'): ("glitch_fx", "glitch"),
        }

        t = self.T()

        if key in toggle_map:
            attr, toast_key = toggle_map[key]
            val = not getattr(self, attr)
            setattr(self, attr, val)
            self.notify(toast_key, val)
        elif key == ord('h'):
            self.show_help = not self.show_help
        elif key == ord('t'):
            self.theme_idx = (self.theme_idx + 1) % len(THEME_NAMES)
            self.notify_text(f"{t['toasts']['theme']}: {THEME_NAMES[self.theme_idx].upper()}")
        elif key == ord('l'):
            self.lang = "en" if self.lang == "az" else "az"
            t2 = self.T()
            self.notify_text(f"{t2['toasts']['lang']}: {self.lang.upper()}")
        elif key == ord('s'):
            self.take_screenshot(frame)
            self.notify("screenshot")
        elif key == ord('r'):
            h, w = frame.shape[:2]
            self.toggle_recording((w, h))
            self.notify("recording_on" if self.recording else "recording_off")
        elif key in (ord('+'), ord('=')):
            self.min_neighbors = min(self.min_neighbors + 1, 15)
            self.notify_text(f"{t['toasts']['sensitivity']}: {self.min_neighbors}")
        elif key in (ord('-'), ord('_')):
            self.min_neighbors = max(self.min_neighbors - 1, 1)
            self.notify_text(f"{t['toasts']['sensitivity']}: {self.min_neighbors}")
        elif key == ord('f'):
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(self.window, cv2.WND_PROP_FULLSCREEN,
                                   cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
            self.notify("fullscreen", self.fullscreen)
        return True

    # ---------------- shutdown ----------------
    def _shutdown(self):
        if self.writer is not None:
            self.writer.release()
        self.cap.release()
        cv2.destroyAllWindows()

        duration = time.time() - self.session_start
        report_path = os.path.join(self.args.out_dir, "mission_debrief.txt")
        with open(report_path, "a", encoding="utf-8") as f:
            f.write(
                "=" * 50 + "\n"
                f"FRS-7 MISSION DEBRIEF — {datetime.now().isoformat()}\n"
                f"Duration:        {duration:.1f}s\n"
                f"Max contacts:    {self.max_faces_seen}\n"
                f"Unique IDs:      {self.tracker.next_id - 1}\n"
                f"Screenshots:     {self.screenshot_count}\n"
                f"Detection log:   {self.log_path}\n"
                + "=" * 50 + "\n\n"
            )
        print(f"Debrief written to {report_path}")


if __name__ == "__main__":
    app = TacticalFaceApp(parse_args())
    app.run()