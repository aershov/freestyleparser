"""Кропы атлета для карточек ленты «Атлеты дня» (линия 2.x).

Превью разметки/клипа - полный кадр, на карточке атлет в нём мелкий.
Кроп: человек в кадре-превью (YOLO person), внутри ROI, ближе к его
центру и крупнее (как у главного атлета трека и умного превью), с
запасом вокруг и в пропорции карточки. Кропы считаются в фоне один раз
и кэшируются в папке дня (.athlete_crops/<имя превью>.jpg).

Чистые функции (pick_box, crop_rect, crop_path) - без torch/cv2.
"""

import os

CROP_DIR = '.athlete_crops'
CROP_ASPECT = 4 / 3      # ширина / высота карточки
CROP_MARGIN = 0.6        # запас вокруг рамки человека (доля её размера)
CROP_MIN_FRAC = 0.15     # кроп не уже этой доли кадра (иначе одно размытое пятно)
CROP_MAX_W = 640         # кроп записывается не шире (px)
DET_CONF = 0.35
FALLBACK_CLASSES = ('boat', 'surfboard')   # нет человека - кроп по лодке
FALLBACK_CONF = 0.25


def crop_path(folder, thumb_path):
    return os.path.join(folder, CROP_DIR, os.path.basename(thumb_path))


def pick_box(boxes, poly=None, min_conf=None):
    """boxes: [(x1, y1, x2, y2, conf)] нормированные (0..1). poly - ROI в
    процентах [(x, y)] или None. Человек внутри ROI, ближе к центру ROI,
    крупнее и увереннее. -> (x1, y1, x2, y2) или None."""
    from track_profile import roi_center_dist
    best = None
    for x1, y1, x2, y2, conf in boxes:
        if conf < (DET_CONF if min_conf is None else min_conf):
            continue
        inside, d = roi_center_dist((x1, y1, x2, y2), poly)
        if not inside:
            continue
        area = max((x2 - x1) * (y2 - y1), 1e-6)
        score = conf * max(0.05, 1.0 - d) * area ** 0.25
        if best is None or score > best[0]:
            best = (score, (x1, y1, x2, y2))
    return best[1] if best else None


def pick_with_fallback(persons, boats, poly=None):
    """Человек (pick_box); если человека в ROI не нашлось (каякер в
    пене/под водой - YOLO видит только лодку) - лодка с тем же выбором."""
    box = pick_box(persons, poly)
    if box is None:
        box = pick_box(boats, poly, min_conf=FALLBACK_CONF)
    return box


def crop_rect(box, width, height, margin=CROP_MARGIN, aspect=CROP_ASPECT,
              min_frac=CROP_MIN_FRAC):
    """Нормированная рамка -> прямоугольник кропа в пикселях (x1, y1, x2,
    y2): рамка с запасом margin, в пропорции aspect, не меньше min_frac
    кадра по ширине, сдвинут внутрь кадра."""
    x1, y1, x2, y2 = box[0] * width, box[1] * height, box[2] * width, box[3] * height
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w = (x2 - x1) * (1 + 2 * margin)
    h = (y2 - y1) * (1 + 2 * margin)
    w = max(w, h * aspect, width * min_frac)
    h = w / aspect
    if w > width:
        w, h = float(width), width / aspect
    if h > height:
        h, w = float(height), height * aspect
    left = min(max(cx - w / 2.0, 0.0), width - w)
    top = min(max(cy - h / 2.0, 0.0), height - h)
    return int(round(left)), int(round(top)), int(round(left + w)), int(round(top + h))


def make_crop(thumb_path, out_path, model, roi=None):
    """Кроп атлета из превью thumb_path в out_path. model - YOLO.
    -> True, если записан (нет человека в ROI - False, кропа нет)."""
    import cv2
    from track_profile import roi_polygon
    import numpy as np
    from utils import imwrite_unicode
    try:
        data = np.fromfile(thumb_path, dtype=np.uint8)   # путь с кириллицей
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        img = None
    if img is None:
        return False
    H, W = img.shape[:2]
    scale = min(1.0, 960.0 / W)
    small = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1.0 else img
    res = model(small, verbose=False)[0]
    sh, sw = small.shape[:2]
    boxes = []
    boats = []
    names = getattr(model, 'names', None) or {}
    for b in res.boxes:
        cls = int(b.cls[0])
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().numpy()]
        item = (x1 / sw, y1 / sh, x2 / sw, y2 / sh, float(b.conf[0]))
        if cls == 0:
            boxes.append(item)
        elif names.get(cls) in FALLBACK_CLASSES:
            boats.append(item)
    box = pick_with_fallback(boxes, boats, roi_polygon(roi))
    if box is None:
        return False
    x1, y1, x2, y2 = crop_rect(box, W, H)
    crop = img[y1:y2, x1:x2]
    if crop.shape[1] > CROP_MAX_W:
        f = CROP_MAX_W / crop.shape[1]
        crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    return bool(imwrite_unicode(out_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 90]))
