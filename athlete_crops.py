"""Кропы атлета для карточек ленты «Атлеты дня» (линия 2.x).

Превью разметки/клипа - полный кадр, на карточке атлет в нём мелкий.
Кроп: человек в кадре-превью (YOLO person), внутри ROI, ближе к его
центру и крупнее (как у главного атлета трека и умного превью), с
запасом вокруг и в пропорции карточки. Кропы считаются в фоне один раз
и кэшируются в папке дня (.athlete_crops/<имя превью>.jpg).

Чистые функции (pick_box, crop_rect, crop_path) - без torch/cv2.
"""

import os

# v2: кроп по треку попытки (thumb_box) или по атлету, ближайшему к центру
# ROI (человек вместе с лодкой) - старые кропы v1 бывали на ждущем в улове
CROP_DIR = os.path.join('.athlete_crops', 'v2')
CROP_ASPECT = 4 / 3      # ширина / высота карточки
CROP_MARGIN = 0.6        # запас вокруг рамки человека (доля её размера)
CROP_MIN_FRAC = 0.15     # кроп не уже этой доли кадра (иначе одно размытое пятно)
CROP_MAX_W = 640         # кроп записывается не шире (px)
DET_CONF = 0.35
FALLBACK_CLASSES = ('boat', 'surfboard')   # лодка - часть атлета (луп: человек под водой)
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


def pick_unit(dets, poly=None):
    """Атлет на кадре-превью без сохранённой рамки трека: детекции
    (человек/лодка, нормированные) группируются в атлетов, как в скане
    (multi_athlete.group_units: человек + его лодка), и берётся атлет
    внутри ROI, ближе к центру ROI и крупнее (как pick_box, но человек
    вместе с лодкой). При лупе (человек под водой, лодка в воздухе)
    это лодка в центре, а не человек вдалеке в улове.
    dets: [(x1,y1,x2,y2,conf,cls)].
    -> (x1, y1, x2, y2) или None."""
    import multi_athlete as ma
    from track_profile import roi_center_dist
    items = [{'box': tuple(d[:4]), 'conf': d[4], 'cls': d[5]} for d in dets
             if d[4] >= (DET_CONF if d[5] == 'person' else FALLBACK_CONF)]
    best = None
    for u in ma.group_units(items, None):
        box = tuple(u['box'])
        inside, dist = roi_center_dist(box, poly)
        if not inside:
            continue
        # как pick_box: ближе к центру, крупнее, увереннее
        area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-6)
        score = u['conf'] * max(0.05, 1.0 - dist) * area ** 0.25
        if best is None or score > best[0]:
            best = (score, box)
    return best[1] if best else None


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


def make_crop(thumb_path, out_path, model, roi=None, box=None):
    """Кроп атлета из превью thumb_path в out_path. box - рамка атлета
    попытки на этом кадре (thumb_box скана, нормированная) - тогда YOLO не
    нужен; иначе model - YOLO и pick_unit.
    -> True, если записан (атлета в ROI не нашлось - False, кропа нет)."""
    import cv2
    from track_profile import roi_polygon
    import numpy as np
    try:
        data = np.fromfile(thumb_path, dtype=np.uint8)   # путь с кириллицей
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        img = None
    if img is None:
        return False
    H, W = img.shape[:2]
    if box is not None:
        return _write_crop(img, crop_rect(box, W, H), out_path)
    scale = min(1.0, 960.0 / W)
    small = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1.0 else img
    res = model(small, verbose=False)[0]
    sh, sw = small.shape[:2]
    dets = []
    names = getattr(model, 'names', None) or {}
    for b in res.boxes:
        name = 'person' if int(b.cls[0]) == 0 else names.get(int(b.cls[0]))
        if name != 'person' and name not in FALLBACK_CLASSES:
            continue
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().numpy()]
        dets.append((x1 / sw, y1 / sh, x2 / sw, y2 / sh, float(b.conf[0]), name))
    box = pick_unit(dets, roi_polygon(roi))
    if box is None:
        return False
    return _write_crop(img, crop_rect(box, W, H), out_path)


def _write_crop(img, rect, out_path):
    import cv2
    from utils import imwrite_unicode
    x1, y1, x2, y2 = rect
    crop = img[y1:y2, x1:x2]
    if crop.shape[1] > CROP_MAX_W:
        f = CROP_MAX_W / crop.shape[1]
        crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    return bool(imwrite_unicode(out_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 90]))
