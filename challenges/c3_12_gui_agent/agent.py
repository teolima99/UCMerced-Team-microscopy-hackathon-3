"""Challenge 3.12: an agent for the twins' GUIs that uses screenshots, mouse and keyboard only.

    python -m mlm3.gui_agent agent.py [--level 1] [--seed N] [--guis sem tem300 tem200]

Seeing: a detector trained on practice screens gives the controls (parse_gui); OCR reads labels and read-outs.
Acting: fixed code per function. A control panel is opened by its name in the View menu, docked or floating; its
buttons and fields are found with the detector; every action is followed by a new screenshot that checks its effect.
Focus and the search for a particle are loops on the live image.
No page source, DOM or API is used here. No language model.
"""
import difflib
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
WEIGHTS = HERE / "weights" / "detector_fp16.pt"
cv2.setNumThreads(2)
sys.path.insert(0, str(HERE))                                # for detector.py, whatever folder the kit is started from
_ocr = None

# The acquire button in the vendor-like looks (words collected from practice screens)
ACQUIRE = {"TEM": ["Acquire", "Save"], "SEM": ["Acquire", "Photo", "Grab", "Capture", "PHOTO"]}


def _dbg(msg):
    if os.environ.get("AGENT_DEBUG"):
        print("   [agent]", msg, flush=True)


# ------------------------------------------------------------------------------------------------ seeing
def norm(t):
    t = str(t).lower()
    for dash in "−–—":
        t = t.replace(dash, "-")
    return re.sub(r"[^a-z0-9+\-<>]", "", t)


def read_texts(img, box=None, scale=1.0):
    """OCR: list of (x0, y0, x1, y1, text) in screen pixels."""
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        n = int(os.environ.get("AGENT_THREADS", 2))              # onnxruntime otherwise takes every core
        try:
            _ocr = RapidOCR(intra_op_num_threads=n, inter_op_num_threads=1)
        except Exception:
            _ocr = RapidOCR()
    x0 = y0 = 0
    if box is not None:
        x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
        img = img[y0:int(box[3]), x0:int(box[2])]
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res, _ = _ocr(np.ascontiguousarray(img[:, :, ::-1]))
    out = []
    for quad, text, _c in res or []:
        q = np.array(quad) / scale
        out.append((q[:, 0].min() + x0, q[:, 1].min() + y0, q[:, 0].max() + x0, q[:, 1].max() + y0, text))
    return out


def find_label(texts, names):
    """The text boxes that are exactly one of the names (case, spaces and punctuation ignored)."""
    want = {norm(n) for n in names}
    return [t for t in texts if norm(t[4]) in want]


def live_image_box(img):
    """The live image: the largest area with strong fine texture (shot noise), found without any label."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = np.abs(g - cv2.GaussianBlur(g, (0, 0), 2))
    busy = (cv2.blur(hp, (25, 25)) > 6).astype(np.uint8)
    busy = cv2.morphologyEx(busy, cv2.MORPH_OPEN, np.ones((31, 31), np.uint8))
    n, _lab, stats, _ = cv2.connectedComponentsWithStats(busy)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, a = stats[i]
    return (x, y, x + w, y + h) if a > 150 * 150 else None


def title_bar(img):
    """The desktop window's title bar: a wide, light grey strip about 28 px high. Returns (x0, y0, x1, y1) or None."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sat = img.max(2).astype(int) - img.min(2)
    light = ((g > 190) & (g < 240) & (sat < 12)).astype(np.uint8)
    runs = cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((1, 301), np.uint8))   # at least 300 px wide
    H = img.shape[0]
    med = np.full(H, np.nan, np.float32)                     # typical grey of the wide light part of each row
    for y in range(min(H, 400)):
        if runs[y].sum() >= 300:
            med[y] = np.median(g[y][runs[y] > 0])
    # the bar is shaded: it gets darker from its top to its bottom, about 30 grey levels over 28 rows;
    # a menu bar or a toolbar under it has one flat colour
    for y0 in range(0, min(H, 400) - 24):
        seg = med[y0:y0 + 24]
        if np.isnan(seg).any():
            continue
        if 15 <= seg[0] - seg[-1] <= 45 and np.all(np.diff(seg) <= 0.6):
            while y0 > 0 and not np.isnan(med[y0 - 1]) and 0 <= med[y0 - 1] - med[y0] <= 3:
                y0 -= 1
            xs = np.flatnonzero(runs[y0 + 12])
            return (int(xs.min()), y0, int(xs.max()) + 1, y0 + 28)
    return None


def maximise(screen):
    """Double-click the title bar so that the window fills the screen (it starts larger than the screen)."""
    img = screen.screenshot()
    bar = title_bar(img)
    if bar is None:
        return img
    # maximised: the bar is at the top and its three round buttons (grey dots at its right end) are on the screen
    g = cv2.cvtColor(img[bar[1]:bar[3], -90:], cv2.COLOR_RGB2GRAY)
    dots = int(((g > 140) & (g < 168)).sum())
    if bar[1] <= 1 and dots > 120:
        return img
    screen.double_click(min(bar[0] + 260, bar[2] - 120), (bar[1] + bar[3]) / 2)
    screen.wait(1.0)
    return screen.screenshot()


# ------------------------------------------------------------------------------------------------ parse_gui
def _label_for(kind, box, texts):
    x0, y0, x1, y1 = box
    inside = [t for t in texts if x0 - 3 <= (t[0] + t[2]) / 2 <= x1 + 3 and y0 - 3 <= (t[1] + t[3]) / 2 <= y1 + 3]
    if kind == "image":
        return ""
    if kind in ("text_field", "slider", "checkbox", "radio"):
        cy = (y0 + y1) / 2
        if kind in ("checkbox", "radio"):                    # the text right of the box
            right = [t for t in texts if t[0] >= x1 - 2 and t[0] - x1 < 40 and abs((t[1] + t[3]) / 2 - cy) < 10]
            if right:
                return min(right, key=lambda t: t[0])[4]
        left = [t for t in texts if t[2] <= x0 + 4 and x0 - t[2] < 160 and abs((t[1] + t[3]) / 2 - cy) < 10]
        if left:
            return max(left, key=lambda t: t[2])[4]
    return " ".join(t[4] for t in sorted(inside, key=lambda t: (round(t[1] / 12), t[0])))


def _read_line(img, box):
    """Read one line of text in a small box (recognition only: the text finder misses short words in a full screen)."""
    c = img[max(0, int(box[1])):int(box[3]), max(0, int(box[0])):int(box[2]), ::-1]
    if min(c.shape[:2]) < 6:
        return ""
    f = 48 / c.shape[0]
    c = cv2.copyMakeBorder(cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC), 4, 4, 12, 12, cv2.BORDER_REPLICATE)
    res, _ = _ocr(np.ascontiguousarray(c), use_det=False, use_cls=False, use_rec=True)
    return res[0][0] if res and float(res[0][1]) > 0.5 else ""


def parse_image(img, device="cpu"):
    """The controls in a screenshot: boxes and types from the detector, labels from OCR."""
    import detector
    texts = read_texts(img)
    out = []
    for box, kind, _s in detector.detect(img, WEIGHTS, device=device):
        out.append(dict(bbox=box, type=kind, label=control_label(img, kind, box, texts)))
    return out


def control_label(img, kind, box, texts):
    label = _label_for(kind, box, texts)
    x0, y0, x1, y1 = box
    if kind in ("button", "menu_item", "tab", "dropdown", "link", "title_bar") and y1 - y0 < 34:
        line = _read_line(img, (x0 + 2, y0 + 2, min(x1 - 2, x0 + 420), y1 - 2))
        label = line if len(line) >= len(label) else label
        label = {"x2": "×2", "X2": "×2", "+2": "÷2", "十": "+"}.get(label.strip(), label)
    if kind == "text_field":                                 # the hint in an empty field names it
        hint = _read_line(img, (x0 + 3, y0 + 2, x1 - 2, y1 - 2))
        if re.search(r"[A-Za-z°µ]", hint):
            label = hint
    return label


def parse_baseline(img):
    """Simple baseline without training: every text that OCR finds is called a button, with a small margin."""
    return [dict(bbox=[t[0] - 6, t[1] - 5, t[2] + 6, t[3] + 5], type="button", label=t[4]) for t in read_texts(img)]


def parse_gui(screen, info):
    """The controls on the screen as it is. The window is larger than the screen, so words at the screen's edges are
    cut; to read them the window is pushed aside by its title bar and then put back exactly where it was."""
    img = screen.screenshot()
    out = parse_image(img)
    W = img.shape[1]
    bar = title_bar(img)
    if bar is None or (bar[0] <= 1 and bar[2] >= W - 1 and bar[1] <= 1):
        return out
    for side, push in (("left", 300), ("right", -360)):
        cut = [e for e in out if e["type"] != "image" and (e["bbox"][0] < 4 if side == "left" else e["bbox"][2] > W - 4)]
        if not cut:
            continue
        x = max(bar[0], 0) + 420 if side == "right" else 500
        y = (bar[1] + bar[3]) / 2
        screen.drag(x, y, x + push, y)
        screen.wait(0.6)
        moved = screen.screenshot()
        try:
            import detector
            found = detector.detect(moved, WEIGHTS, device="cpu")
            texts = read_texts(moved)
            for e in cut:
                b = e["bbox"]
                inner = (b[2] if side == "left" else b[0]) + push       # the edge that was visible before
                c = [(q, k) for q, k, _s in found if k == e["type"] and abs(q[1] - b[1]) < 5 and abs(q[3] - b[3]) < 5
                     and abs((q[2] if side == "left" else q[0]) - inner) < 6]
                if c:
                    e["label"] = control_label(moved, e["type"], c[0][0], texts) or e["label"]
        finally:
            screen.drag(x + push, y, x, y)
            screen.wait(0.6)
    _dbg("parse: window back in place: %s" % (title_bar(screen.screenshot()) == bar))
    return out


# ------------------------------------------------------------------------------------------------ read-outs
def _num(s):
    return float(s.replace(",", "").replace(" ", ""))


_UNIT = {"nm": 1e-3, "um": 1.0, "µm": 1.0, "μm": 1.0, "mm": 1e3}


def read_status(texts):
    """What the GUI shows, wherever it is on the screen: magnification, high tension (kV), stage X, Y (um), and on
    the TEM the beam diameter (um), the screen current (nA) and what is under the centre of the image."""
    st = {}
    for k, t in enumerate(texts):
        s = t[4].replace("−", "-")
        m = re.search(r"Mag\w*\s*[:=]?\s*([\d][\d,\. ]*)\s*([kM]?)\s*[x×]", s) or \
            re.search(r"^\s*(?:LM|Mi|SA|Mh|M)\s*[·\.\-:•]?\s*([\d][\d,\.]*)\s*([kM]?)\s*[x×X]", s)
        if m and "mag" not in st:
            try:
                st["mag"] = _num(m.group(1)) * {"": 1, "k": 1e3, "M": 1e6}[m.group(2)]
            except ValueError:
                pass
        m = re.search(r"(?:EHT|HT|HV)\s*[:=]?\s*([\d\.]+)\s*kV", s) or re.search(r"^\s*(\d{2,3})\s*kV\s*[·\.\-:•]?\s*spot", s) or \
            re.search(r"([\d\.]+)\s*kV\s*[·\.\-:•]?\s*WD", s)
        if m and "kv" not in st:
            st["kv"] = float(m.group(1))
        m = re.search(r"Stage\s*[:=]?\s*(-?[\d\.]+)\s*,\s*(-?[\d\.]+)\s*(mm|um|µm|μm|nm)", s)
        if m and "stage_um" not in st:
            st["stage_um"] = (float(m.group(1)) * _UNIT[m.group(3)], float(m.group(2)) * _UNIT[m.group(3)])
        m = re.search(r"(-?\d+\.\d{3})\s*[,\.;]?\s*(-?\d+\.\d{3})\s*mm", s)      # SEM stage panel: "65.000, 65.000 mm"
        if m and "stage_um" not in st:
            st["stage_um"] = (float(m.group(1)) * 1e3, float(m.group(2)) * 1e3)
        m = re.search(r"x\s*(-?[\d\.]+)\s*(nm|um|µm|μm)\s*y\s*(-?[\d\.]+)\s*(nm|um|µm|μm)", s)
        if m and "stage_um" not in st:
            st["stage_um"] = (float(m.group(1)) * _UNIT[m.group(2)], float(m.group(3)) * _UNIT[m.group(4)])
        m = re.search(r"(\d+(?:\.\d+)?)\s*(nm|[uµμ]m|mm)\s*beam", s)
        if m and "beam_um" not in st:
            st["beam_um"] = float(m.group(1)) * _UNIT[m.group(2)]
        if re.search(r"screen\s*current", s, flags=re.I) and "current" not in st:
            below = [u for u in texts if abs((u[0] + u[2]) / 2 - (t[0] + t[2]) / 2) < 90 and 0 < u[1] - t[1] < 50
                     and re.fullmatch(r"\s*[\d\.]+\s*", u[4])]
            if below:
                st["current"] = float(min(below, key=lambda u: u[1])[4])
        m = re.search(r"under\s*centre\s*(.+)", s)
        if m:
            st["under_centre"] = re.split(r"sample", m.group(1))[0].strip()
    if "kv" not in st:                                       # a bare value in a high-tension panel: "5.00 kV"
        for t in texts:
            m = re.search(r"^\s*(?:Beam On\s*[-·]\s*)?([\d\.]+)\s*kV\s*$", t[4])
            if m:
                st["kv"] = float(m.group(1))
                break
    return st


# ------------------------------------------------------------------------------------------------ panels
# Every look has a View menu that lists the control panels; only the names differ. These are the names used by the
# vendor-like looks (from the menus of practice screens and the simulators' layout file). A name is compared as text.
PANEL_NAMES = {
    "TEM": {
        "info": ["Main", "Information", "Vac", "Vacuum", "Info"],
        "gun": ["High Voltage Control", "HV/Filament operation", "Gun", "FEG Control"],
        "beam": ["Specimen / Beam", "Beam / Column valve", "Gun / Beam", "Beam Settings", "Column"],
        "mode": ["Lens Mode", "Column mode control", "EM Mode", "Mode", "Optics Mode"],
        "mag": ["MAG / CAM L", "Magnification"],
        "focus": ["OBJ FOCUS", "Focus"],
        "illum": ["BRIGHTNESS / SPOT SIZE", "Brightness / Spot", "Illumination", "Intensity / Spot size", "Probe"],
        "align": ["Alignment Panel for Maintenance", "Alignment", "Adjust", "Direct Alignments"],
        "ap": ["Aperture", "Movable aperture", "Apertures"],
        "stage": ["Stage", "Stage operation", "Goniometer", "Stage2"],
        "camera": ["Camera View", "Camera", "Camera Control"],
        "scan": ["STEM SCAN", "STEM", "STEM Imaging", "Scan Control"],
        "det": ["DETECTOR", "Signal", "STEM Detectors", "STEM Detector", "Scan Channels"],
        "eds": ["EDS", "EDX"]},
    "SEM": {
        "info": ["Observation", "Data display", "SEM Status", "Info Panel", "Status"],
        "vacuum": ["Specimen Chamber", "Vacuum"],
        "gun": ["HT / Gun", "HV / Emission", "Gun", "Electron Beam", "Column"],
        "beam": ["Probe Current", "Probe Current / Aperture", "Beam", "Beam Intensity", "Beam Current"],
        "align": ["Alignment", "Apertures", "Alignments", "Lens Alignment"],
        "focus": ["FOCUS / STIG", "Focus / Stigma", "Focus / Stigmation", "WD & Focus", "Focus / Stigmator"],
        "mag": ["MAG", "Magnification", "Scanning: Mag", "View Field"],
        "scan": ["SCAN", "Scan", "Scanning"],
        "det": ["Signal", "Signal / Brightness", "Detectors", "SEM Detectors & Mixer"],
        "stage": ["Stage Navigator", "Stage", "Stage Control"],
        "auto": ["Auto", "Auto Functions"]}}


# a floating panel lower than this (pixels) has been cut: it holds a picture or a wide button at its margin
LEAST_HEIGHT = {"SEM": {"mag": 190, "focus": 190, "scan": 220, "stage": 380, "gun": 165},
                "TEM": {"mag": 80, "focus": 80, "illum": 70, "stage": 250, "camera": 140, "beam": 70}}


def _best_name(text, names, floor=0.84):
    """(similarity, group) of a text read on the screen against all panel names."""
    t = re.sub(r"[^a-z0-9]", "", text.lower())
    best = (0.0, None)
    for g, ns in names.items():
        for n in ns:
            r = difflib.SequenceMatcher(None, t, re.sub(r"[^a-z0-9]", "", n.lower())).ratio()
            if r > best[0]:
                best = (r, g)
    return best if best[0] >= floor else (best[0], None)


def _mid(t):
    return (t[0] + t[2]) / 2, (t[1] + t[3]) / 2


def menu_item(screen, top, choose, what):
    """Open a menu of the menu bar and click the entry that `choose(texts)` picks. Returns the screenshots before the
    menu was opened and right after the click."""
    before = maximise(screen)
    for attempt in range(3):
        bar = read_texts(before, (0, 24, 1100, 60), scale=2)
        hit = None
        for t in bar:
            i = t[4].lower().find(top.lower())
            if i >= 0:                                       # OCR sometimes joins two neighbours: take the part of the box
                w = (t[2] - t[0]) / max(1, len(t[4]))
                hit = (t[0] + i * w, t[1], t[0] + (i + len(top)) * w, t[3])
                break
        if hit is None:
            raise RuntimeError("menu '%s' not found in the menu bar" % top)
        screen.click(*_mid(hit))
        screen.wait(0.4)
        img = screen.screenshot()
        items = read_texts(img, (hit[0] - 14, hit[3] + 4, hit[0] + 340, 620), scale=1.5)
        it = choose(items)
        if it is not None:
            screen.click(*_mid(it))
            return before, screen.screenshot()
        screen.key("Escape")
        screen.click(780, 14)                                # an empty place of the title bar: closes the menu
        screen.wait(0.6)
        before = screen.screenshot()
    raise RuntimeError("no entry for %s in the menu '%s' (read: %s)" % (what, top, ", ".join(t[4] for t in items)))


def close_floating(screen):
    """Window > Close floating panels: a free view of the live image."""
    def choose(items):
        c = [t for t in items if "closefloat" in norm(t[4])]
        return c[0] if c else None
    menu_item(screen, "Window", choose, "closing the floating panels")
    screen.wait(0.4)


class Panel:
    """A control panel on the screen: its box, the texts in it and its controls (detector)."""

    def __init__(self, screen, group, box):
        self.screen, self.group, self.box = screen, group, box
        self.refresh(True)

    def refresh(self, controls=False):
        self.img = self.screen.screenshot()
        self.texts = read_texts(self.img, self.box, scale=2)
        if controls:
            import detector
            x0, y0, x1, y1 = self.box
            self.controls = [(tuple(b), k) for b, k, _s in detector.detect(self.img, WEIGHTS, device="cpu", score_min=0.4)
                             if x0 <= (b[0] + b[2]) / 2 <= x1 and y0 <= (b[1] + b[3]) / 2 <= y1 and k != "title_bar"]

    def buttons(self):
        return [b for b, k in self.controls if k == "button"]

    def label(self, b):
        """The text on a control."""
        return norm(" ".join(t[4] for t in self.texts if b[0] - 2 <= _mid(t)[0] <= b[2] + 2 and b[1] - 2 <= _mid(t)[1] <= b[3] + 2))

    def button(self, names):
        want = {norm(n) for n in names}
        c = [b for b in self.buttons() if self.label(b) in want]
        if c:
            return c[0]
        t = find_label(self.texts, names)
        if t:
            return t[0][:4]
        long = [n for n in want if len(n) > 4]
        c = [b for b in self.buttons() if any(difflib.SequenceMatcher(None, self.label(b), n).ratio() > 0.84 for n in long)]
        return c[0] if c else None

    def pair(self, labels):
        """The two buttons (down / up, in unknown order) of a quantity: in the row of its label, else in the row
        under it. Arrow signs cannot be read by OCR, so only the position counts; which is which is learned by use."""
        want = [norm(n) for n in labels]
        # OCR often loses a thin letter ("llumination"), so long words need not match exactly
        same = lambda a: any(a == w or (len(w) > 5 and difflib.SequenceMatcher(None, a, w).ratio() > 0.88) for w in want)
        ys = [_mid(t)[1] for t in self.texts if same(re.sub(r"[=:]", "", norm(t[4])))
              and not any(_inside(t, b) for b in self.buttons())]      # "MAG" can also be a mode button
        for y in sorted(ys, reverse=True):
            small = [b for b in self.buttons()]
            row = sorted([b for b in small if abs(_mid(b)[1] - y) < 11], key=lambda b: b[0])
            if len(row) < 2:
                under = [b for b in small if 8 < _mid(b)[1] - y < 40]
                if under:
                    y1 = min(_mid(b)[1] for b in under)
                    row = sorted([b for b in under if abs(_mid(b)[1] - y1) < 8], key=lambda b: b[0])
            if len(row) >= 2:
                return row[:2]
        return None

    def click(self, b):
        self.screen.click(*_mid(b))


def _flash_box(img, later):
    """The docked panel that the View menu has just brought into view is outlined in orange for a second."""
    a, b = img.astype(int), later.astype(int)
    m = ((a[..., 0] - a[..., 2]) - (b[..., 0] - b[..., 2]) > 40) & (a[..., 0] - a[..., 2] > 50)
    m[:54] = False
    cols, rows = np.flatnonzero(m.sum(0) > 40), np.flatnonzero(m.sum(1) > 150)
    if len(cols) < 2 or len(rows) < 1 or not 200 < cols[-1] - cols[0] < 330:
        return None
    ys = np.flatnonzero(m[:, cols].any(1))
    return (int(cols[0]), int(ys[0]), int(cols[-1]) + 1, int(ys[-1]) + 1)


def _float_box(img, names, group):
    """A floating panel that has just been opened: its title bar is found by the detector and checked by its text;
    its lower end by its plain left margin."""
    import detector
    best = None
    bars = [q for q, kind, _s in detector.detect(img, WEIGHTS, device="cpu", score_min=0.4)
            if kind == "title_bar" and q[1] > 50 and 200 < q[2] - q[0] < 330]
    for q in bars:
        seen = [t[4] for t in read_texts(img, (q[0], q[1] - 30, q[2], q[3] + 30), scale=2)] + \
               [_read_line(img, (q[0] + 4, q[1] + 2, q[2] - 24, q[3] - 2))]
        r = max(_best_name(t, {group: names[group]}, 0)[0] for t in seen)
        if best is None or r > best[0]:
            best = (r, q, seen)
    if best is None or (best[0] < 0.6 and len(bars) > 1):
        _dbg("floating panel not found (%s)" % (best,))
        return None
    q = best[1]
    x0, y0, t = int(round(q[0])), int(q[1]), q
    # the left edge of the panel: the last step in colour along the title bar before its text begins
    rows = img[int(t[1]) + 4:int(t[3]) - 3].astype(int)
    edge = max([x for x in range(max(1, x0 - 12), x0 + 8)
                if np.median(np.abs(rows[:, x] - rows[:, x - 1]).max(1)) > 8], default=x0)
    ends = []
    for x in range(edge + 1, edge + 6):                      # the column of the margin that stays plain the longest
        col = img[:, min(x, img.shape[1] - 1)].astype(int)
        y = int(t[3]) + 34
        ref, end = col[min(y, len(col) - 1)], min(len(col) - 1, y + 520)
        while y < end and np.abs(col[y:y + 3] - ref).max(1).min() < 14:
            y += 1
        if y < end:                                          # plain to the very end: not a panel's margin
            ends.append(y)
    x0, y = edge, max(ends, default=int(t[3]) + 34)
    return (max(0, x0), max(0, y0), min(img.shape[1], int(q[2]) + 2), y)


def open_panel(screen, info, group):
    """Bring the control panel of a group into view with the View menu, docked or floating."""
    names = PANEL_NAMES[info["instrument"]]
    if info.get("level", 1) >= 2:
        close_floating(screen)

    def choose(items):
        s = sorted(((_best_name(t[4], names), t) for t in items), key=lambda u: -u[0][0])
        s = [t for (r, g), t in s if g == group]
        return s[0] if s else None
    for attempt in range(5):
        before, img = menu_item(screen, "View", choose, "the %s panel" % group)
        screen.wait(1.6)
        later = screen.screenshot()
        box = _flash_box(img, later)
        if box is not None and box[3] > 900 and box[1] > 420 and attempt == 0:
            # at the lower end of the screen a status bar or a pop-up list can cover it: scroll the column up, look again
            screen.scroll((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, dy=300)
            screen.wait(0.6)
            screen.scroll(760, 78, dy=-3000)                 # at the column's end the wheel moves the page: put it back
            screen.wait(0.6)
            continue
        if box is None and info.get("level", 1) >= 2:
            box = _float_box(later, names, group)
        if box is not None and box[3] - box[1] > 30:
            p = Panel(screen, group, box)
            least = LEAST_HEIGHT[info["instrument"]].get(group, 0)
            if info.get("level", 1) >= 2 and box[3] - box[1] < least:         # the lower end was found too early
                box = (box[0], box[1], box[2], min(box[1] + least + 90, img.shape[0]))
                p = Panel(screen, group, box)
            _dbg("panel %s at %s: %d controls; %s" % (group, box, len(p.controls), " | ".join(t[4] for t in p.texts)[:160]))
            return p
        _dbg("panel %s: not located, again" % group)
        if info.get("level", 1) >= 2:
            close_floating(screen)
    raise RuntimeError("the %s panel was not found" % group)


def field_row(panel, n, go):
    """The n first fields of the topmost field row. A filled field is sometimes missed by the detector, and then the
    numbers would go into the wrong fields (Y and Z instead of X and Y), so the row is completed by its spacing."""
    f = sorted([b for b, k in panel.controls if k == "text_field"], key=lambda b: (b[1], b[0]))
    want = {norm(g) for g in go}
    if n == 1:                                               # one field and its button: the topmost such button gives the row
        c = sorted([b for b in panel.buttons() if panel.label(b) in want] or find_label(panel.texts, go), key=lambda b: b[1])
        if not c:
            raise RuntimeError("no button (%s) in the %s panel" % (", ".join(go), panel.group))
        y = _mid(c[0])[1]
        row = [b for b in f if abs(_mid(b)[1] - y) < 12]
        x = min([b[0] for b in f], default=panel.box[0] + 112)
        return (row[:1] or [(x, y - 12, x + 60, y + 12)]), c[0]
    if len(f) < 2:
        raise RuntimeError("%d fields expected in the %s panel, %d seen" % (n, panel.group, len(f)))
    row = sorted([b for b in f if abs(b[1] - f[0][1]) < 10], key=lambda b: b[0])
    if len(row) >= 2:
        pitch = min(q[0] - p[0] for p, q in zip(row, row[1:]))
        left = max([t[2] for t in panel.texts if abs(_mid(t)[1] - _mid(row[0])[1]) < 9 and t[0] < panel.box[0] + 60
                    and not re.match(r"^[\d\.]+$", t[4])], default=panel.box[0] + 60)
        while row[0][0] - pitch > left - 6:
            row.insert(0, (row[0][0] - pitch, row[0][1], row[0][2] - pitch, row[0][3]))
    if len(row) < n:
        raise RuntimeError("%d fields expected in the %s panel, %d seen" % (n, panel.group, len(row)))
    y = _mid(row[0])[1]
    c = [b for b in panel.buttons() if panel.label(b) in want and b[1] > row[0][1] - 12]
    c = c or [t for t in find_label(panel.texts, go) if t[1] > row[0][1] - 12]
    return row[:n], min(c, key=lambda b: abs(_mid(b)[1] - y)) if c else None


def set_field(panel, values, go):
    """Type numbers into the fields of the topmost field row of a panel and press the button that applies them. Before
    the button is pressed the fields are read: a number in the wrong field could drive the stage into a lens."""
    screen = panel.screen
    row, button = field_row(panel, len(values), go)
    for b, v in zip(row, values):
        screen.click(b[0] + min(10, (b[2] - b[0]) / 2), _mid(b)[1])      # the right part can lie under the next button
        screen.key("Control+a")
        screen.key("Delete")                                 # an empty value (Z) leaves that axis where it is
        if v:
            screen.type(v)
    if len(values) > 1:
        screen.wait(0.3)
        seen = read_texts(screen.screenshot(), (panel.box[0], _mid(row[0])[1] - 45, panel.box[2] + 8, _mid(row[0])[1] + 45), scale=2)
        for b, v in [(b, v) for b, v in zip(row, values) if v]:
            got = re.sub(r"[^\d]", "", "".join(t[4] for t in seen if _inside(t, (b[0] - 4, b[1] - 3, b[2] + 4, b[3] + 3))))
            digits = re.sub(r"[^\d]", "", v)                  # a narrow field shows only a part of the number
            if not (got and (got[:3] in digits or got[-3:] in digits)):
                _dbg("field check: typed %s, read '%s'" % (v, got))
                if panel.group == "stage" and len(values) == 3:          # SEM: the third field is the height
                    raise RuntimeError("the typed number %s is not seen in its field" % v)
    if button is None:                                       # the button is not seen: Enter in the field does the same
        screen.key("Enter")
    else:
        screen.click(*_mid(button))
    screen.wait(0.8)


def read_value(panel, pattern):
    """First number that matches the pattern in a panel: (value, unit) or None."""
    panel.refresh()
    for t in panel.texts:
        m = re.search(pattern, t[4].replace("−", "-").replace("–", "-"))
        if m:
            return m
    return None


# ------------------------------------------------------------------------------------------------ the live image
def image_box(screen, img=None, panel=None):
    """The visible part of the live image, without a floating panel that lies over it."""
    img = screen.screenshot() if img is None else img
    b = live_image_box(img[100:])
    if b is None:
        return None
    b = [int(b[0]), int(b[1]) + 100, int(b[2]), int(b[3]) + 100]
    if panel is not None:
        p = panel.box
        if p[0] < b[2] and p[2] > b[0] and p[1] < b[3] and p[3] > b[1]:
            parts = [[b[0], b[1], p[0], b[3]], [p[2], b[1], b[2], b[3]], [b[0], b[1], b[2], p[1]], [b[0], p[3], b[2], b[3]]]
            b = max(parts, key=lambda q: max(0, q[2] - q[0]) * max(0, q[3] - q[1]))
    return b if min(b[2] - b[0], b[3] - b[1]) > 220 else None


def _gray(img, box):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)[box[1]:box[3], box[0]:box[2]].astype(np.float32)


def live_frames(screen, box, n, gap=0.8):
    """n different frames of the live image. On a busy computer the view can be slower than the screenshots; two
    pictures of the same frame would make its noise look like detail of the specimen."""
    out = [_gray(screen.screenshot(), box)]
    for _ in range(25 * n):
        screen.wait(gap)
        g = _gray(screen.screenshot(), box)
        if np.abs(g - out[-1]).mean() > 0.2:
            out.append(g)
        if len(out) >= n:
            break
    if len(out) < 2:
        raise RuntimeError("the live image does not change in %s: no live view" % (box,))
    return out


def detail(screen, box, settle=2.5, frames=4):
    """Fine detail of the live image that does not change between frames, in units of the noise. The product of two
    frames, each reduced to one band of fine detail, averages to the strength of the true detail; the noise of the two
    frames is independent and averages to zero. Divided by the noise, the automatic contrast of the view drops out."""
    screen.wait(settle)
    # the first frame can still belong to the setting before: it is left out
    fs = [band(g) for g in live_frames(screen, box, frames + 1)[1:]]
    n = len(fs)
    signal = float(np.mean([(fs[i] * fs[j]).mean() for i in range(n) for j in range(i)]))
    return 100 * signal / max(float(np.mean([(f * f).mean() for f in fs])) - signal, 1e-6)


def band(g, fine=(1.0, 2.0), m=45):
    """The fine detail of a picture, without its rim (text overlays, scale bar)."""
    return (cv2.GaussianBlur(g, (0, 0), fine[0]) - cv2.GaussianBlur(g, (0, 0), fine[1]))[m:-m, 10:-10]


def _peak(xs, ys):
    """Position of the maximum of a curve: a parabola through the best point and its two neighbours."""
    o = np.argsort(xs)
    x, y = np.array(xs, float)[o], np.array(ys, float)[o]
    i = int(np.argmax(y))
    if 0 < i < len(x) - 1:
        c = np.polyfit(x[i - 1:i + 2] - x[i], y[i - 1:i + 2], 2)
        if c[0] < 0:
            return x[i] + float(np.clip(-c[1] / (2 * c[0]), x[i - 1] - x[i], x[i + 1] - x[i]))
    return x[i]


def park(panel, info):
    """Level 2: drag a floating panel by its title bar to the left edge of the screen, beside the live image."""
    if info.get("level", 1) < 2:
        return panel
    x0, y0, x1, y1 = panel.box
    dx, dy = 4 - x0, 62 - y0
    panel.screen.drag(x0 + 70, y0 + 13, x0 + 70 + dx, y0 + 13 + dy)
    panel.screen.wait(0.8)
    p = Panel(panel.screen, panel.group, (4, 62, x1 + dx, min(y1 + dy, 1000)))
    _dbg("panel %s moved to the left edge: %d controls, %d before" % (panel.group, len(p.controls), len(panel.controls)))
    return p


# ------------------------------------------------------------------------------------------------ SEM
GO = ["Go", "GO", "Move", "Go To"]
SET = ["Set", "SET", "OK"]


def sem_mag(panel):
    m = read_value(panel, r"^\D*(\d[\d,\.]*)\s*[x×X]")
    if m is None:
        raise RuntimeError("magnification not readable in its panel")
    return float(re.sub(r"[,\.]", "", m.group(1)))


def sem_set_mag(screen, info, value=None, factor=None):
    """Type a magnification; returns (before, after) as the panel shows them."""
    p = open_panel(screen, info, "mag")
    old = sem_mag(p)
    v = value if value is not None else old * factor
    for _ in range(2):
        set_field(p, ["%d" % round(v)], SET)
        screen.wait(1.0)
        new = sem_mag(p)
        if abs(new / v - 1) < 0.03:
            break
    _dbg("magnification %s -> %s (wanted %.0f)" % (old, new, v))
    return old, new


def sem_wd(panel):
    m = read_value(panel, r"(\d+\.\d{3,4})\s*mm")
    if m is None:
        raise RuntimeError("working distance not readable in its panel")
    return float(m.group(1))


def sem_set_wd(panel, mm):
    for _ in range(2):
        set_field(panel, ["%.4f" % mm], SET)
        if abs(sem_wd(panel) - mm) < 0.0006:
            return
    raise RuntimeError("the working distance did not take the value %.4f mm" % mm)


def sem_goto(screen, info, x_mm, y_mm):
    p = open_panel(screen, info, "stage")
    for _ in range(2):
        set_field(p, ["%.5f" % x_mm, "%.5f" % y_mm, ""], GO)
        screen.wait(2.0)
        st = stage_um(p)
        _dbg("stage typed %.5f, %.5f mm; the panel shows %s um" % (x_mm, y_mm, st))
        if abs(st[0] - x_mm * 1e3) < 1.1 and abs(st[1] - y_mm * 1e3) < 1.1:
            return p
    raise RuntimeError("the stage did not reach the position")


def _balls(img, box):
    """Bright round objects in the SEM image: (x, y, diameter) in screen pixels."""
    g = cv2.GaussianBlur(_gray(img, box), (0, 0), 2)
    med = float(np.median(g))
    mad = float(np.median(np.abs(g - med))) * 1.48 + 1e-3
    m = cv2.morphologyEx((g > med + 4 * mad).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        (x, y), r = cv2.minEnclosingCircle(c)
        if r >= 5 and cv2.contourArea(c) > 0.62 * np.pi * r * r and 45 < y < g.shape[0] - 45:
            out.append((x + box[0], y + box[1], 2 * r))
    return out


def sem_find_feature(screen, info):
    """Look for a tin ball in the image, bring it to the centre with the stage and magnify until it is clearly
    seen (an eighth of the image width). If no ball is seen, move on by one field."""
    for attempt in range(6):
        p = open_panel(screen, info, "mag")
        m = read_value(p, r"(\d[\d\.,]*)\s*(nm|[uµμ]m|mm)\s*$")
        if m is None:
            raise RuntimeError("field width not readable")
        field = float(m.group(1).replace(",", "")) * _UNIT[m.group(2)]
        mag = sem_mag(p)
        p = open_panel(screen, info, "stage")
        x, y = stage_um(p)
        if info.get("level", 1) >= 2:
            close_floating(screen)
            screen.wait(1.0)
        img = screen.screenshot()
        box = image_box(screen, img)
        if box is None:
            raise RuntimeError("live image not found")
        width = (box[3] - box[1]) * 4 / 3                    # the image is 4 : 3; its right part can be hidden
        cx, cy, scale = box[0] + width / 2, (box[1] + box[3]) / 2, field / width
        balls = _balls(img, box)
        _dbg("image %s, field %.1f um, %d balls" % (box, field, len(balls)))
        big = [b for b in balls if b[2] > 14] or balls
        if not big:
            sem_goto(screen, info, round(x + field * (attempt + 1) * (-1) ** attempt) / 1e3, y / 1e3)
            continue
        b = min(big, key=lambda b: np.hypot(b[0] - cx, b[1] - cy) - 2 * min(b[2], 25))
        dx, dy = (b[0] - cx) * scale, -(b[1] - cy) * scale
        # whole micrometres: the GUI shows the stage in steps of 1 um
        sem_goto(screen, info, round(x + dx) / 1e3, round(y + dy) / 1e3)
        f = np.clip(width / 8 / b[2], 1, 8)
        if f > 1.3:
            sem_set_mag(screen, info, value=mag * f)
        if info.get("level", 1) >= 2:
            close_floating(screen)
        screen.wait(3.0)
        img = screen.screenshot()
        now = _balls(img, box)
        near = [q for q in now if np.hypot(q[0] - cx, q[1] - cy) < width / 5 and q[2] > 25]
        _dbg("ball of %.1f um moved by %.1f, %.1f um; now at the centre: %s" % (b[2] * scale, dx, dy, [tuple(int(v) for v in q) for q in near]))
        if near:
            return
    raise RuntimeError("no tin ball found")


def sem_focus(screen, info):
    """Focus series: magnify (the depth of focus is too large to judge at low magnification), step the working
    distance, measure the fine detail of the live image at each step, go to the maximum, refine, magnify back."""
    old, _ = sem_set_mag(screen, info, value=60000)
    p = park(open_panel(screen, info, "focus"), info)
    wd0 = sem_wd(p)
    box = image_box(screen, panel=p)
    if box is None:
        raise RuntimeError("live image not found")
    seen, last = {}, [None]

    def measure(um):
        # the SEM page draws one new frame after each change and then keeps it: wait for that frame
        if um in seen:
            return
        sem_set_wd(p, wd0 + um / 1e3)
        for _ in range(20):
            screen.wait(1.0)
            g = _gray(screen.screenshot(), box)
            if last[0] is None or np.abs(g - last[0]).mean() > 0.2:
                break
        screen.wait(1.5)
        last[0] = _gray(screen.screenshot(), box)
        seen[um] = float((band(last[0]) ** 2).mean())        # the noise adds the same amount at every step
    for um in (-60, -40, -20, 0, 20, 40, 60):
        measure(um)
    for _ in range(4):                                       # the maximum at the end of the range: go on
        best = max(seen, key=seen.get)
        if best not in (min(seen), max(seen)):
            break
        measure(best + (30 if best > 0 else -30))
    best = max(seen, key=seen.get)
    for um in (best - 10, best + 10):
        measure(um)
    best = max(seen, key=seen.get)
    for um in (best - 5, best + 5):
        measure(um)
    um = _peak(list(seen), list(seen.values()))
    _dbg("focus series (um: detail): " + ", ".join("%g: %.1f" % (k, seen[k]) for k in sorted(seen)) + " -> %.1f" % um)
    sem_set_wd(p, wd0 + um / 1e3)
    sem_set_mag(screen, info, value=old)


# ------------------------------------------------------------------------------------------------ TEM
TEM_VALUE = {"mag": (r"(\d[\d,\.]*)\s*([kM]?)\s*[x×X]", {"": 1.0, "k": 1e3, "M": 1e6}),
             "focus": (r"([+-]?\s*\d[\d,\.]*)\s*(nm|[uµμ]m|mm)", {"nm": 1.0, "um": 1e3, "µm": 1e3, "μm": 1e3, "mm": 1e6})}
TEM_LABEL = {"mag": ["Magnification", "Mag"], "focus": ["Defocus", "Focus", "C10 (defocus)"],
             "illum": ["Brightness", "Illumination", "Intensity", "C2 (beam size)"]}


def tem_value(panel, key):
    """Magnification, or defocus in nm, as its panel shows it."""
    pat, unit = TEM_VALUE[key]
    for _ in range(3):
        m = read_value(panel, pat)
        if m is not None:
            return float(re.sub(r"[,\s]", "", m.group(1))) * unit[m.group(2)]
        panel.screen.wait(0.7)
    raise RuntimeError("%s not readable in its panel" % key)


def drive(panel, key, read, goal, log=False, rounds=8, limit=60):
    """Bring a value that is changed by two step buttons to a goal. The first press shows which button raises the
    value and how large a step is (kept for later calls); then the needed number of presses is made and the value is
    read again."""
    g = np.log if log else (lambda v: v)
    if not hasattr(panel, "steps"):
        panel.steps, panel.pairs = {}, {}
    pair = panel.pairs.get(key) or panel.pair(TEM_LABEL[key])
    if pair is None:
        raise RuntimeError("no pair of step buttons in the %s panel" % key)
    cur, step = read(), panel.steps.get(key)                 # step: change of g(value) by one press of pair[1]
    for _ in range(rounds):
        need = g(goal) - g(cur)
        if abs(need) < (0.05 if log else 1e-6):
            break
        n = 1 if step is None else int(round(need / step))
        if n == 0:
            break
        n = int(np.clip(n, -limit, limit))
        for _k in range(abs(n)):
            panel.click(pair[1] if n > 0 else pair[0])
            panel.screen.wait(0.12)
        panel.screen.wait(1.2)
        new = read()
        if step is not None and not log and abs(-new - cur - n * step) < 0.4 * abs(step) and abs(new - cur - n * step) > abs(step):
            new = -new                                       # a minus sign that OCR has missed
        _dbg("%s: %d presses, %.6g -> %.6g (goal %.6g)" % (key, n, cur, new, goal))
        if new != cur:
            if step is None or log:
                step = (g(new) - g(cur)) / n
        elif step is None:
            pair = pair[::-1]                                # at the end of the range: the other button
        cur = new
    panel.steps[key], panel.pairs[key] = step, pair
    return cur


def tem_set_mag(screen, info, value=None, factor=None):
    p = open_panel(screen, info, "mag")
    old = tem_value(p, "mag")
    return old, drive(p, "mag", lambda: tem_value(p, "mag"), value or old * factor, log=True)


def tem_focus_by(screen, info, nm, p=None):
    """Change the defocus by a number of nm with the focus buttons, coarse steps first, then fine."""
    p = p or open_panel(screen, info, "focus")
    read = lambda: tem_value(p, "focus")
    goal = read() + nm
    for size in ("Coarse", "Fine"):
        b = p.button([size])
        if b is not None:
            p.click(b)
            screen.wait(0.3)
            getattr(p, "steps", {}).pop("focus", None)
        cur = drive(p, "focus", read, goal)
    return cur


def _pad(panel):
    """The cross of four arrow buttons: (left, right, up, down)."""
    bs = panel.buttons()
    for h in bs:
        x, y = _mid(h)
        near = lambda dx, dy: next((b for b in bs if abs(_mid(b)[0] - x - dx) < 10 and abs(_mid(b)[1] - y - dy) < 8), None)
        w, v = h[2] - h[0] + 3, h[3] - h[1] + 3
        arms = [near(-w, 0), near(w, 0), near(0, -v), near(0, v)]
        if all(a is not None for a in arms):
            return arms
    return None


def stage_um(panel):
    """Stage x, y in um, from the stage panel or from any other place on the screen that shows it."""
    for k in range(4):
        panel.refresh()
        texts = panel.texts if k < 3 else read_texts(panel.img)
        st = read_status(texts + [(0, 0, 0, 0, " ".join(t[4] for t in texts))]).get("stage_um")
        if st:
            return np.array(st)
        panel.screen.wait(0.7)
    raise RuntimeError("stage position not readable in its panel")


def tem_stage_by(screen, info, dx, dy, p=None):
    """Move the stage by dx, dy (um): with the X / Y fields, or with the arrows where the panel has no fields."""
    p = p or open_panel(screen, info, "stage")
    start = stage_um(p)
    goal = start + [dx, dy]
    if sum(k == "text_field" for _b, k in p.controls) >= 2:
        for _ in range(2):
            set_field(p, ["%.3f" % goal[0], "%.3f" % goal[1]], ["Go", "Start"])
            screen.wait(1.0)
            cur = stage_um(p)
            if np.abs(cur - goal).max() < 0.05:
                break
        _dbg("stage %s -> %s (goal %s)" % (start, cur, goal))
        return p
    pad = _pad(p)
    if pad is None:
        raise RuntimeError("neither stage fields nor arrows found")
    # the arrows follow the screen, which is turned against the stage axes: learn the move of 'right' and of 'up'
    cols, cur = [], start
    for b in (pad[1], pad[2]):
        for _ in range(3):
            p.click(b)
            screen.wait(0.1)
        screen.wait(0.8)
        new = stage_um(p)
        cols.append((new - cur) / 3)
        cur = new
    M = np.array(cols).T
    for _ in range(5):
        n = np.linalg.solve(M, goal - cur)
        n = np.round(n).astype(int)
        if not n.any():
            break
        for k, (pos, neg) in zip(n, ((pad[1], pad[0]), (pad[2], pad[3]))):
            for _ in range(min(150, abs(int(k)))):
                p.click(pos if k > 0 else neg)
                screen.wait(0.05)
        screen.wait(1.0)
        cur = stage_um(p)
        _dbg("stage arrows %s presses -> %s (goal %s)" % (n, cur, goal))
    return p


def beam_um(screen):
    """Beam diameter in the text that lies over the live image ("spot 3 - 1.07 um beam"). Small grey text: it is read
    at three enlargements and the value that most readings agree on is taken. The live noise behind the text is
    averaged over a few pictures first."""
    fs, got = [], []
    for _ in range(5):
        fs.append(screen.screenshot().astype(np.float32))
        screen.wait(0.4)
    img = np.mean(fs, axis=0).astype(np.uint8)
    for scale in (2, 1.5, 3):
        for t in read_texts(img, (0, 100, img.shape[1], 320), scale=scale):
            m = re.search(r"spot\s*\d\s*\W{0,2}\s*(\d+(?:[\.,]\d+)?)\s*(nm|[uµμ]m|mm)\s*beam", t[4]) or \
                re.search(r"(?:^|\s)(\d+(?:[\.,]\d+)?)\s*(nm|[uµμ]m|mm)\s*beam", t[4])
            if m:
                got.append(float(m.group(1).replace(",", ".")) * _UNIT[m.group(2)])
        if len(got) > len(set(got)):
            break
    return max(got, key=got.count) if got else None


def tem_valve(screen, info):
    """The valve button is a toggle: the message "Column valves closed" in the live image decides whether to press."""
    closed = lambda: any("valvesclosed" in norm(t[4]) for t in read_texts(screen.screenshot()))
    p = open_panel(screen, info, "beam")
    b = [q for q in p.buttons() if "valve" in p.label(q)] or [q for q in p.buttons() if p.label(q) in ("openclose", "open/close")]
    t = [t for t in p.texts if "valve" in norm(t[4]) and not norm(t[4]).startswith("beamcolumn")]
    target = b[0] if b else (t[-1] if t else None)
    if target is None:
        raise RuntimeError("no column-valve control in its panel")
    for k in range(4):
        if not closed():
            screen.wait(1.5)
            if not closed():
                if info.get("level", 1) < 2 or k:
                    return
                close_floating(screen)                       # the panel itself may lie over the message
                if not closed():
                    return
                return tem_valve(screen, info)
        _dbg("valves closed: pressing '%s'" % p.label(target))
        p.click(target)
        screen.wait(3.0)
    raise RuntimeError("the screen still says that the column valves are closed")


def _inside(t, box):
    x, y = _mid(t)
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


LIVE = ["Start View", "Run", "Live", "Search", "View"]


def tem_live(screen, info):
    """Running camera view instead of the fluorescent screen: its grey levels are scaled, so weak contrast can be
    seen. After an acquisition the view keeps the last picture: a picture without changing noise is not live."""
    p = open_panel(screen, info, "camera")
    b = p.button(LIVE)
    if b is None:
        raise RuntimeError("no live-view button in the camera panel")
    for _ in range(4):
        img = screen.screenshot()
        camera = any("SEARCH" in t[4].upper() for t in read_texts(img, (0, 100, img.shape[1], 320), scale=2)
                     if not _inside(t, p.box))
        screen.wait(1.5)
        new = screen.screenshot()
        moving = (np.abs(img.astype(int) - new).max(2)[100:] > 0).sum() > 2000
        _dbg("camera view: %s, %s" % ("on" if camera else "off", "running" if moving else "frozen"))
        if camera and moving:
            return
        p.click(b)
        screen.wait(4.0)
    if not camera:
        raise RuntimeError("the live camera view does not run")


def _centre_box(box, f=0.6):
    w, h = box[2] - box[0], box[3] - box[1]
    return [int(box[0] + w * (1 - f) / 2), int(box[1] + h * (1 - f) / 2), int(box[2] - w * (1 - f) / 2), int(box[3] - h * (1 - f) / 2)]


def wide_beam(screen, info):
    """The beam must cover the whole picture: its dark rim would take up the automatic contrast of the camera view.
    Spreads a beam that is too small; returns its old diameter (um), or None if nothing was changed."""
    d = beam_um(screen) or beam_um(screen)
    if d is None or d > 0.95:
        return None
    change_beam_diameter(screen, info, 1.3 / d)
    return d


def beam_back(screen, info, old):
    d = beam_um(screen) or beam_um(screen)
    if old and d:
        change_beam_diameter(screen, info, old / d)


def tem_focus(screen, info):
    """Defocus series on the live image. At the focus the phase contrast of the thin support film vanishes: the fine
    grain of the film is weakest there (the minimum-contrast criterion) and grows on both sides. Single values
    scatter, so the focus is the centre of a symmetric valley fitted to all of them, not the lowest value."""
    old = tem_value(open_panel(screen, info, "mag"), "mag")
    if not 1.4e5 < old < 2.5e5:
        tem_set_mag(screen, info, value=190000)
    beam = wide_beam(screen, info)
    tem_live(screen, info)                                   # after the magnification: an overexposed view shows no noise
    p = park(open_panel(screen, info, "focus"), info)
    read = lambda: tem_value(p, "focus")
    box = image_box(screen, panel=p)
    if box is None:
        raise RuntimeError("live image not found")
    box = _centre_box(box, 0.75)
    start, seen = read(), []

    def measure(nm):
        cur = drive(p, "focus", read, nm, rounds=3)
        seen.append((cur, detail(screen, box)))

    def steps(name):
        b = p.button([name])
        if b is not None:
            p.click(b)
            getattr(p, "steps", {}).pop("focus", None)       # another step size
    steps("Coarse")
    measure(start - 2500)
    seen.clear()                                             # the first value after the change of magnification is not reliable
    for k in range(-5, 6):
        measure(start + 500 * k)
    for wider in (1, 2, 3, 0):
        c = _valley(seen)
        for d in (-250, 0, 250):
            measure(c + d)
        c = _valley(seen)
        near = [v for x, v in seen if abs(x - c) < 270]
        lo, hi = min(x for x, _v in seen), max(x for x, _v in seen)
        if lo + 300 < c < hi - 300 and np.mean(near) < 0.6 * np.median([v for _x, v in seen]):
            break                                            # a real valley: clearly below the rest of the series
        _dbg("no clear valley near %.0f nm: " % c + ", ".join("%.0f: %.1f" % q for q in sorted(seen)))
        if not wider:
            drive(p, "focus", read, start)
            raise RuntimeError("no focus found in the defocus series")
        for k in (1, 2, 3):                                  # go on at both ends of the range
            measure(lo - 500 * k)
        for k in (1, 2, 3):
            measure(hi + 500 * k)
    steps("Fine")
    for d in (-120, 0, 120):
        measure(c + d)
    c = _valley([q for q in seen if abs(q[0] - c) < 900])
    _dbg("defocus series (nm: detail): " + ", ".join("%.0f: %.1f" % q for q in sorted(seen)) + " -> %.0f" % c)
    drive(p, "focus", read, c)
    beam_back(screen, info, beam)
    if not 1.4e5 < old < 2.5e5:
        tem_set_mag(screen, info, value=old)


def _valley(points):
    """Centre (nm) of a symmetric valley b + s (1 - exp(-|x - c| / width)), s > 0, with the least squared error on
    the square root of the values (the amplitude of the grain)."""
    x, y = np.array([q[0] for q in points], float), np.sqrt(np.clip([q[1] for q in points], 0, None))
    best = (np.inf, x[int(np.argmin(y))])
    for width in (300.0, 700.0, 1500.0):
        for c in np.arange(x.min(), x.max() + 1, 10.0):
            A = np.column_stack([1 - np.exp(-np.abs(x - c) / width), np.ones(len(x))])
            sol = np.linalg.lstsq(A, y, rcond=None)[0]
            if sol[0] > 0:
                best = min(best, (float(((A @ sol - y) ** 2).sum()), c))
    return float(best[1])


def _frames(screen, box, n=4):
    return np.mean(live_frames(screen, box, n), axis=0)


def _particles(g):
    """Compact objects that stand out from the grain of the film (gold particles: dark in focus, with a bright centre
    when far out of focus): (x, y, diameter, strength) in the picture."""
    f = cv2.GaussianBlur(g, (0, 0), 3) - cv2.GaussianBlur(g, (0, 0), 25)
    mad = float(np.median(np.abs(f - np.median(f)))) * 1.48 + 1e-3
    cs, _ = cv2.findContours((np.abs(f - np.median(f)) > 6 * mad).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        (x, y), r = cv2.minEnclosingCircle(c)
        if 3 <= r <= 70 and cv2.contourArea(c) > 0.45 * np.pi * r * r and 12 < x < g.shape[1] - 12 and 12 < y < g.shape[0] - 12:
            out.append((x, y, 2 * r, abs(float(f[int(y), int(x)])) / mad))
    return out


def _shift(a, b):
    """Shift (px) of picture b against picture a by cross-correlation."""
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    f = lambda g: np.fft.rfft2((cv2.GaussianBlur(g, (0, 0), 3) - cv2.GaussianBlur(g, (0, 0), 20)) * w)
    c = np.fft.irfft2(f(b) * np.conj(f(a)), a.shape)
    y, x = np.unravel_index(int(np.argmax(c)), c.shape)
    return np.array([x - a.shape[1] if x > a.shape[1] / 2 else x, y - a.shape[0] if y > a.shape[0] / 2 else y], float)


def tem_find_feature(screen, info):
    """Look for a gold particle in the camera image; if there is none, move on with the stage; then bring the particle
    to the centre. How the picture moves with the stage (scale and rotation) is measured with two small moves."""
    old, mag = tem_set_mag(screen, info, value=94000)
    beam = wide_beam(screen, info)
    tem_live(screen, info)
    p = park(open_panel(screen, info, "stage"), info)
    screen.wait(2.0)
    box = _centre_box(image_box(screen, panel=p) or [520, 130, 1300, 900], 0.84)
    px_um = 0.37e-3 * 190000 / mag                           # rough; only sets the size of the test moves
    field = px_um * min(box[2] - box[0], box[3] - box[1])
    for k in range(17):                                      # the 8 neighbours, then a wider ring (holes are 1 to 2 um wide)
        g = _frames(screen, box)
        found = _particles(g)
        _dbg("find_feature: field %.2f um, %d particles" % (field, len(found)))
        if found:
            break
        step = [(1, 0), (0, 1), (-1, 0), (-1, 0), (0, -1), (0, -1), (1, 0), (1, 0)][k % 8]
        far = 0.8 if k < 8 else 2.2
        tem_stage_by(screen, info, step[0] * field * far, step[1] * field * far, p)
        screen.wait(2.0)
    else:
        raise RuntimeError("no particle found after 17 fields")
    x0 = stage_um(p)
    off = np.inf
    for sign in (1, -1):                                     # if the first calibration is not a plain rotation, once more
        cols, last, pos = [], _frames(screen, box), stage_um(p)
        for d in ((sign, 0), (0, sign)):
            tem_stage_by(screen, info, d[0] * 70 * px_um, d[1] * 70 * px_um, p)
            screen.wait(2.0)
            new, at = _frames(screen, box), stage_um(p)
            cols.append((_shift(last, new), at - pos))
            last, pos = new, at
        S, D = np.array([c[0] for c in cols]).T, np.array([c[1] for c in cols]).T
        l0, l1 = np.hypot(*S[:, 0]), np.hypot(*S[:, 1])
        if min(l0, l1) < 25 or not 0.75 < l0 / l1 < 1.33 or abs(S[:, 0] @ S[:, 1]) > 0.25 * l0 * l1:
            _dbg("stage calibration not usable (picture shifts %s px)" % S.T.tolist())
            continue
        M = S @ np.linalg.inv(D)                             # px per um
        c, now = np.array([last.shape[1] / 2, last.shape[0] / 2]), _particles(last)
        if not now:
            continue
        q = min(now, key=lambda q: np.hypot(q[0] - c[0], q[1] - c[1]) - 4 * q[2])
        move = np.linalg.solve(M, c - np.array(q[:2]))
        tem_stage_by(screen, info, move[0], move[1], p)
        screen.wait(2.0)
        end = _particles(_frames(screen, box))
        off = min([np.hypot(q[0] - c[0], q[1] - c[1]) for q in end], default=np.inf)
        _dbg("particle moved by %s um; now %.0f px from the centre" % (move, off))
        break
    if off > 60:
        cur = stage_um(p)
        tem_stage_by(screen, info, x0[0] - cur[0], x0[1] - cur[1], p)
    beam_back(screen, info, beam)
    tem_set_mag(screen, info, value=old)


# ------------------------------------------------------------------------------------------------ functions
def open_gun_valve(screen, info):
    if info["instrument"] == "SEM":
        p = open_panel(screen, info, "gun")
        b = p.button(["Open", "OPEN", "Gun Valve Open", "Valve Open"])
        if b is None:
            raise RuntimeError("no button that opens the gun valve in its panel")
        _dbg("gun valve: pressing '%s'" % p.label(b))
        p.click(b)
        screen.wait(1.5)
        return
    tem_valve(screen, info)


def acquire_image(screen, info):
    """One image with the acquire button of the camera (TEM) or scan (SEM) panel."""
    screen.key("Escape")                                     # an image viewer left open would cover the controls
    p = open_panel(screen, info, "camera" if info["instrument"] == "TEM" else "scan")
    b = p.button(ACQUIRE[info["instrument"]])
    if b is None:
        raise RuntimeError("no acquire button in its panel (looked for %s)" % ", ".join(ACQUIRE[info["instrument"]]))
    _dbg("acquire: pressing '%s'" % p.label(b))
    p.click(b)
    screen.wait(12.0)
    screen.key("Escape")
    screen.wait(0.5)


def change_magnification(screen, info, factor):
    if info["instrument"] == "TEM":
        tem_set_mag(screen, info, factor=factor)
    else:
        sem_set_mag(screen, info, factor=factor)


def change_beam_diameter(screen, info, factor):
    """TEM: the diameter is written over the live image. If it cannot be read, steps of the usual size (1.28) are counted."""
    p = open_panel(screen, info, "illum")
    d0 = beam_um(screen) or beam_um(screen)
    if d0 is not None:
        _dbg("beam %.3g um" % d0)

        def read():
            for _ in range(3):
                d = beam_um(screen)
                if d is not None:
                    return d
            raise RuntimeError("beam diameter no longer readable")
        drive(p, "illum", read, d0 * factor, log=True)
        return
    pair = p.pair(TEM_LABEL["illum"])
    if pair is None:
        raise RuntimeError("no brightness buttons found")
    for _ in range(int(round(abs(np.log(factor)) / np.log(1.28)))):
        p.click(pair[1] if factor > 1 else pair[0])
        screen.wait(0.5)


def find_feature(screen, info):
    (sem_find_feature if info["instrument"] == "SEM" else tem_find_feature)(screen, info)


def maximize_focus(screen, info):
    (sem_focus if info["instrument"] == "SEM" else tem_focus)(screen, info)


def store_image(screen, info, folder):
    p = open_panel(screen, info, "stage")
    st = stage_um(p)
    if info.get("level", 1) >= 2:
        close_floating(screen)
    img = maximise(screen)
    kv = read_status(read_texts(img)).get("kv") or read_status(read_texts(img, (0, 100, img.shape[1], 320), scale=2)).get("kv")
    if kv is None:
        kv = read_status(open_panel(screen, info, "gun").texts).get("kv")
    if kv is None:
        raise RuntimeError("high tension not readable")
    box = image_box(screen, img) or [0, 0, img.shape[1], img.shape[0]]
    path = Path(folder) / ("image_HT%gkV_X%.3fum_Y%.3fum.png" % (kv, st[0], st[1]))
    Image.fromarray(img[box[1]:box[3], box[0]:box[2]]).save(path)
    return str(path)


def run_api_sequence(screen, info, calls):
    """Translates each call of the kit's list (valve, magnification, defocus or working distance, stage, acquisition)
    into GUI actions; an unknown call stops the sequence."""
    for c in calls:
        if "column_valves.open" in c or "CHAMBER_VALVE" in c:
            open_gun_valve(screen, info)
        elif "magnification.value" in c:
            tem_set_mag(screen, info, value=float(c.split("=")[1]))
        elif "defocus" in c:
            tem_focus_by(screen, info, float(c.split("+=")[1]) * 1e9)
        elif "relative_move" in c:
            dx, dy = [float(v) * 1e6 for v in re.findall(r"[xy]=(-?[\d.]+(?:e-?\d+)?)", c)]
            tem_stage_by(screen, info, dx, dy)
        elif "acquire_camera_image" in c or "Grab" in c:
            acquire_image(screen, info)
        elif "AP_MAG" in c:
            sem_set_mag(screen, info, value=float(re.findall(r'"([\d.]+)"', c)[0]))
        elif "AP_WD" in c:
            sem_set_wd(open_panel(screen, info, "focus"), float(c.split(",")[1].strip(" )")) * 1e3)
        elif "MoveStage" in c:
            x, y = [float(v) for v in c[c.index("(") + 1:].split(",")[:2]]
            sem_goto(screen, info, x * 1e3, y * 1e3)
        else:
            raise NotImplementedError("call not implemented: " + c)
