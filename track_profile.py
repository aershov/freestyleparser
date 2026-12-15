"""Профиль попытки по треку главного атлета.

Раньше профиль попытки копился по самому уверенному человеку в кадре
(AthleteZoneProfiler) или по 2-3 крупнейшим кропам любых людей в клипе
(attempts_v2.profile_from_clip). Если в кадре двое (ждущий в улове,
следующий атлет), профиль смешивал людей. Здесь каждый человек ведётся
своим треком (multi_athlete.MultiAthleteTracker), у каждого трека свой
накопитель (как в AthleteZoneProfiler: жилет/шлем HSV с качеством
0.5 + насыщенность, OSNet, лодка юнита), а профиль попытки - накопитель
главного трека (select_main_track).

Замер на 2026-08-22 (166 попыток, 23 атлета): узнавание внутри дня 48% ->
83% при 1.8% ошибок, лучший кандидат 80% -> 95%.

Модуль без UI-строк; torch/ultralytics/attempts_v2 подтягиваются лениво
(select_main_track и разбор ROI - чистые функции).
"""

import os

import numpy as np

import multi_athlete as ma

PROFILE_VERSION = 'track/v1'
# сэмплы в первые/последние EDGE_SEC клипа или зоны - хвост предыдущей
# попытки и заход следующего атлета: главным трек по ним не становится
EDGE_SEC = 2.0
CLIP_RATE = 3.0          # сэмплов в секунду для уже нарезанных клипов
SAMPLE_WIDTH = 600       # как в скане (YOLO_MAX_WIDTH)
DET_CONF = 0.4           # как YOLO_CONFIDENCE_THRESHOLD
TARGET_CLASSES = ('person', 'boat', 'surfboard')
BOAT_DIM = 18
# Цвет лодки «без воды» (boat2): 36 бинов hue по пикселям рамки лодки,
# насыщенным и не похожим на воду/пену вокруг лодки, + доля таких
# пикселей. Надёжный (однотонная лодка, не сливается с водой) цвет -
# вето/бонус в похожести (athlete_groups).
BOAT2_BINS = 36
BOAT2_DIM = BOAT2_BINS + 1


# === ROI ===

def roi_is_rect(roi):
    return bool(roi) and len(roi) == 4 and all(isinstance(v, (int, float)) for v in roi)


def roi_polygon(roi):
    """ROI (прямоугольник L,T,R,B или полигон [(x, y)], проценты) ->
    полигон в процентах; None - весь кадр."""
    if not roi:
        return None
    if roi_is_rect(roi):
        left, top, right, bottom = roi
        return [(left, top), (right, top), (right, bottom), (left, bottom)]
    return [tuple(p) for p in roi]


def roi_center_dist(box, poly):
    """Нормированная рамка (0..1) -> (внутри ROI, расстояние центра рамки
    до центра ROI в долях полуразмера ROI: 0 - центр, ~1 - край)."""
    cx, cy = (box[0] + box[2]) * 50.0, (box[1] + box[3]) * 50.0  # в процентах
    if not poly:
        return True, float(np.hypot(cx - 50, cy - 50) / 50.0)
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    mx, my = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    hw, hh = max((max(xs) - min(xs)) / 2.0, 1e-6), max((max(ys) - min(ys)) / 2.0, 1e-6)
    d = float(np.hypot((cx - mx) / hw, (cy - my) / hh))
    return ma.point_in_polygon(cx, cy, poly), d


# === Выбор главного трека ===

def select_main_track(tracks, clip_duration, roi=None, edge_sec=EDGE_SEC):
    """Главный атлет попытки.

    tracks: {track_id: [(t, box), ...]} - наблюдения трека, t в секундах от
    начала клипа/зоны, box - нормированная рамка (0..1) в кадре.
    Счёт трека - сумма по наблюдениям ВНУТРИ ROI весов 1 / (1 + d), d -
    расстояние до центра ROI (атлет в бочке ближе к центру, ждущий в улове -
    у края). Наблюдения в первые и последние edge_sec не считаются (хвост
    предыдущей попытки, заход следующего атлета), если у кого-то есть
    наблюдения в середине; иначе (короткий клип) - считаются все.
    При равенстве - больше наблюдений в ROI. -> track_id или None."""
    poly = roi_polygon(roi)
    lo, hi = edge_sec, clip_duration - edge_sec
    scored = {}
    for tid, obs in tracks.items():
        core = edge = 0.0
        n_in = 0
        for t, box in obs:
            inside, d = roi_center_dist(box, poly)
            if not inside:
                continue
            w = 1.0 / (1.0 + d)
            n_in += 1
            if lo <= t <= hi:
                core += w
            else:
                edge += w
        if n_in:
            scored[tid] = (core, edge, n_in)
    if not scored:
        return None
    if any(s[0] > 0 for s in scored.values()):
        return max(scored, key=lambda k: (scored[k][0], scored[k][2]))
    return max(scored, key=lambda k: (scored[k][1], scored[k][2]))


# === Накопление признаков ===

class _TrackAccumulator:
    """Признаки одного трека - как в AthleteZoneProfiler."""

    def __init__(self, av2):
        self._av2 = av2
        self.vest = av2.Bank()
        self.helmet = av2.Bank()
        self.reid = av2.Bank()
        self.boat_bins = np.zeros(BOAT_DIM)
        self.boat2 = np.zeros(BOAT2_BINS)
        self.boat2_kf = []
        self.last_embed_t = None
        self.obs = []                 # [(t, нормированная рамка)]

    def add(self, t, frame, person_box, boat_boxes, embedder, embed_interval):
        import cv2
        av2 = self._av2
        x1, y1, x2, y2 = person_box
        fh, fw = frame.shape[:2]
        x1, x2 = max(x1, 0), min(x2, fw)
        y1, y2 = max(y1, 0), min(y2, fh)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)

        def region(ry0, ry1, rx0, rx1):
            crop = frame[max(int(y1 + bh * ry0), 0):int(y1 + bh * ry1),
                         max(int(x1 + bw * rx0), 0):int(x1 + bw * rx1)]
            if crop.size == 0:
                return None, 0.0
            sat = float(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 1].mean()) / 255.0
            return crop, 0.5 + sat

        vc, vq = region(0.25, 0.75, 0.15, 0.85)
        if vc is not None:
            self.vest.add(av2.hsv_hist(vc), vq)
        hc, hq = region(0.0, 0.22, 0.2, 0.8)
        if hc is not None:
            self.helmet.add(av2.hsv_hist(hc), hq)
        if embedder is not None and (self.last_embed_t is None
                                     or t - self.last_embed_t >= embed_interval - 1e-6):
            crop = frame[int(y1):int(y2), int(x1):int(x2)]
            if crop.size:
                self.reid.add(embedder.embed(crop), vq)
                self.last_embed_t = t
        pcx, pcy = (x1 + x2) / 2, (y1 + y2) / 2
        best = None
        for bx1, by1, bx2, by2 in boat_boxes:
            hb = av2.hue_bins(frame[max(int(by1), 0):int(by2), max(int(bx1), 0):int(bx2)])
            if hb is None:
                continue
            bins, sat = hb
            if bins[int(np.argmax(bins))] < av2.BOAT_MIN_FRAC:
                continue
            dd = np.hypot(pcx - (bx1 + bx2) / 2, pcy - (by1 + by2) / 2)
            q = np.sqrt((bx2 - bx1) * (by2 - by1)) * (0.3 + sat) / (1 + dd / 200)
            if best is None or q > best[0]:
                best = (q, bins, (bx1, by1, bx2, by2))
        if best is not None:
            self.boat_bins += best[1] * best[0]
            sig = boat_signature(frame, best[2], person_box)
            if sig is not None:
                self.boat2 += sig[0] * sig[1]
                self.boat2_kf.append(sig[1])

    def boat2_vector(self):
        """-> вектор BOAT2_DIM (нормированная гистограмма + средняя доля
        «чистых» пикселей) или None."""
        if not self.boat2_kf or self.boat2.sum() <= 0:
            return None
        return np.concatenate([self.boat2 / self.boat2.sum(),
                               [float(np.mean(self.boat2_kf))]])


def boat_signature(frame, boat_box, person_box=None):
    """Цвет лодки без воды на одном кадре: пиксели рамки лодки (без
    рамки человека), насыщенные и светлые, чья пара hue/saturation
    заметно чаще в лодке, чем в кольце вокруг неё (вода, пена, брызги).
    -> (гистограмма BOAT2_BINS по hue, доля таких пикселей) или None."""
    import cv2
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in boat_box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(fw, x2), min(fh, y2)
    w, h = x2 - x1, y2 - y1
    if w < 4 or h < 4:
        return None
    rx1, ry1 = max(0, x1 - w // 2), max(0, y1 - h // 2)
    rx2, ry2 = min(fw, x2 + w // 2), min(fh, y2 + h // 2)
    hsv = cv2.cvtColor(frame[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2HSV)
    inner = np.zeros(hsv.shape[:2], bool)
    inner[y1 - ry1:y2 - ry1, x1 - rx1:x2 - rx1] = True
    ring = ~inner
    if person_box is not None:
        px1, py1, px2, py2 = [int(round(v)) for v in person_box]
        pm = np.zeros_like(inner)
        pm[max(0, py1 - ry1):max(0, py2 - ry1), max(0, px1 - rx1):max(0, px2 - rx1)] = True
        inner &= ~pm
        ring &= ~pm
    H, S, V = (hsv[..., i].astype(int) for i in range(3))
    hs = (H // 10) * 4 + np.minimum(S // 64, 3)
    n_in = int(inner.sum())
    if n_in < 50 or ring.sum() < 50:
        return None
    boat_d = np.bincount(hs[inner], minlength=72) / n_in
    water_d = np.bincount(hs[ring], minlength=72) / max(int(ring.sum()), 1)
    keep = inner & (S >= 70) & (V >= 50) & (boat_d[hs] > 2.0 * water_d[hs])
    kf = float(keep.sum()) / n_in
    if keep.sum() < 20:
        return None
    hist = np.bincount(H[keep] * BOAT2_BINS // 180, minlength=BOAT2_BINS).astype(float)
    return hist / hist.sum(), kf


class TrackZoneProfiler:
    """Профиль попытки по треку главного атлета. Интерфейс как у
    AthleteZoneProfiler: on_sample(sec, frame, results) на каждом сэмпле
    открытой зоны, result(start, end) при её закрытии.

    frame - кадр, в координатах которого рамки results (сэмпл 600px после
    ROI); roi - ROI этого кадра в процентах (полигон или None, если кадр
    уже обрезан прямоугольником)."""

    def __init__(self, start, roi=None, reid_embed_rate=5.0, embedder=None,
                 model_names=None, rate=1.0):
        import attempts_v2
        self._av2 = attempts_v2
        self.start = start
        self.roi = roi
        self._poly = roi_polygon(roi)
        self.embedder = embedder
        self.embed_interval = 1.0 / max(0.01, float(reid_embed_rate or 5.0))
        self.model_names = model_names
        self.tracker = ma.MultiAthleteTracker(
            rate=max(rate, 0.1), min_pause=3.0, min_strength=0.5,
            window_size=max(2, int(round(rate))), zone=False)
        self.tracks = {}              # track_id -> _TrackAccumulator
        self.thumb_t = None
        self._thumb_d = None

    def _dets(self, results):
        names = self.model_names
        dets = []
        for r in results or []:
            for box in r.boxes:
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                name = names[cls] if names is not None else ''
                if name in TARGET_CLASSES and conf >= DET_CONF:
                    dets.append({'box': tuple(float(v) for v in box.xyxy[0].cpu().numpy()),
                                 'conf': conf, 'cls': name})
        return dets

    def on_sample(self, sec, frame, results):
        import cv2
        if results is None or frame is None:
            return
        fh, fw = frame.shape[:2]
        units = ma.group_units(self._dets(results), (fw, fh))
        if not units:
            self.tracker.step(sec, [])
            return
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        for u in units:
            x1, y1, x2, y2 = [int(round(v)) for v in u['box']]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(fw, x2), min(fh, y2)
            u['color'], u['mass'] = ma.hue_hist(hsv[y1:y2, x1:x2])
            u['_px'] = u['person_box']
            u['_boats'] = [m['box'] for m in u['members'] if m['cls'] != 'person']
            u['box'] = [x1 / fw, y1 / fh, x2 / fw, y2 / fh]
            u['in_zone'] = True
        self.tracker.step(sec, units)
        alive = list(self.tracker.tracks)
        t = sec - self.start
        for u in units:
            pb = u['_px']
            if pb is None:
                continue
            tr = next((x for x in alive if x.last_box is u['box']), None)
            if tr is None:
                continue
            nbox = (pb[0] / fw, pb[1] / fh, pb[2] / fw, pb[3] / fh)
            inside, d = roi_center_dist(nbox, self._poly)
            if not inside:
                continue   # ждущий в улове / на берегу - в профиль не идёт
            acc = self.tracks.get(tr.id)
            if acc is None:
                acc = self.tracks[tr.id] = _TrackAccumulator(self._av2)
            acc.obs.append((t, nbox))
            acc.add(t, frame, pb, u['_boats'], self.embedder, self.embed_interval)
            if self._thumb_d is None or d < self._thumb_d:
                self._thumb_d, self.thumb_t = d, sec

    def main_track(self, duration):
        tid = select_main_track({k: a.obs for k, a in self.tracks.items()},
                                duration, self.roi)
        return self.tracks.get(tid) if tid is not None else None

    def result(self, start, end):
        acc = self.main_track(end - start)
        vest = helmet = reid = boat = boat2 = None
        if acc is not None:
            boat2 = acc.boat2_vector()
            vest, helmet, reid = acc.vest.mean(), acc.helmet.mean(), acc.reid.mean()
            if acc.boat_bins.sum() > 0:
                boat = acc.boat_bins / acc.boat_bins.sum()
        return {'start': start, 'end': end,
                'thumb_t': self.thumb_t if self.thumb_t is not None else start,
                'vest': vest, 'helmet': helmet, 'reid': reid, 'boat': boat,
                'boat2': boat2,
                'boat_top': int(np.argmax(boat)) if boat is not None else None,
                'profile_version': PROFILE_VERSION}


def full_vector(r):
    """Результат профайлера -> вектор 1664 (HSV жилета + OSNet, L2) как в
    attempt_profiles.npz; None - нет OSNet-части."""
    import attempts_v2
    if r.get('reid') is None:
        return None
    vest = r['vest'] if r.get('vest') is not None else np.zeros(attempts_v2.VEST_DIM)
    full = np.concatenate([vest, r['reid']])
    return full / max(np.linalg.norm(full), 1e-9)


def prepare_sample(frame, roi, width=SAMPLE_WIDTH):
    """Кадр клипа -> (вход YOLO, кадр для кропов, ROI кадра) - как
    _Detector._infer в скане: прямоугольник обрезается, вне полигона
    кадр для YOLO затемняется (людей вне ROI детектор не видит)."""
    import cv2
    if roi_is_rect(roi):
        h, w = frame.shape[:2]
        left, top, right, bottom = roi
        frame = frame[int(h * top / 100):int(h * bottom / 100),
                      int(w * left / 100):int(w * right / 100)]
        roi = None
    scale = width / frame.shape[1] if frame.shape[1] > width else 1.0
    small = cv2.resize(frame, None, fx=scale, fy=scale) if scale != 1.0 else frame.copy()
    yolo_in = small
    if roi:
        h, w = small.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = np.array([(int(w * x / 100), int(h * y / 100)) for x, y in roi], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        yolo_in = cv2.bitwise_and(small, small, mask=mask)
    return yolo_in, small, roi


def _clip_profile(clip_path, roi, model, embedder, rate, start=None, end=None):
    """Один проход по клипу (или по отрезку start..end исходника) ->
    результат TrackZoneProfiler или None."""
    import attempts_v2
    from utils import open_capture, open_capture_seekable
    cap = open_capture(clip_path) if start is None else open_capture_seekable(clip_path)
    if not cap.isOpened():
        return None
    try:
        fps = cap.get(attempts_v2.cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps / rate)))
        if start is not None:
            cap.set(attempts_v2.cv2.CAP_PROP_POS_MSEC, float(start) * 1000.0)
        last = None if end is None else int((float(end) - float(start or 0.0)) * fps)
        prof = None
        fi = 0
        while last is None or fi <= last:
            if not cap.grab():
                break
            if fi % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yolo_in, small, sroi = prepare_sample(frame, roi)
                if prof is None:
                    prof = TrackZoneProfiler(0.0, sroi, reid_embed_rate=rate,
                                             embedder=embedder,
                                             model_names=model.names, rate=rate)
                prof.on_sample(fi / fps, small, model(yolo_in, verbose=False))
            fi += 1
    finally:
        cap.release()
    return prof.result(0.0, fi / fps) if prof is not None else None


def profile_from_clip_track(clip_path, roi=None, model=None, embedder=None,
                            rate=CLIP_RATE):
    """Профиль уже нарезанного клипа по треку главного атлета (~3 с на
    клип на MPS). roi - ROI дня (проценты, как в processing.yaml). Если с
    ROI атлета не нашлось (ROI дня менялся между файлами, а в
    processing.yaml - последний), повтор по всему кадру.
    -> {'vest': 1664, 'boat': 18, 'profile_version'} или None."""
    import attempts_v2
    if model is None:
        model = attempts_v2._get_model()
    if embedder is None:
        embedder = attempts_v2._get_embedder(attempts_v2.default_device())
    r = _clip_profile(clip_path, roi, model, embedder, rate)
    full = full_vector(r) if r is not None else None
    if full is None and roi:
        r = _clip_profile(clip_path, None, model, embedder, rate)
        full = full_vector(r) if r is not None else None
    if full is None:
        return None
    boat = r['boat'] if r['boat'] is not None else np.zeros(BOAT_DIM)
    out = {'vest': full, 'boat': boat, 'profile_version': PROFILE_VERSION}
    if r.get('boat2') is not None:
        out['boat2'] = r['boat2']
    return out


def boat2_none():
    """boat2 «считали - цвета лодки нет»: гистограмма нулевая (цвет не
    участвует в группах), но в npz строка не нулевая - не пересчитывать."""
    b = np.zeros(BOAT2_DIM)
    b[-1] = 1e-6
    return b


def has_boat2(profile):
    """Цвет лодки уже посчитан (в том числе «нет цвета»)."""
    b = (profile or {}).get('boat2')
    return b is not None and float(np.sum(b)) > 0


def boat2_from_video(path, roi=None, model=None, start=None, end=None, rate=CLIP_RATE):
    """Только цвет лодки «без воды» для старого профиля (без OSNet - в
    ~2 раза быстрее полного профиля): клип целиком или отрезок
    start..end исходника (разметка скана). -> вектор BOAT2_DIM;
    boat2_none() - атлет или его лодка не найдены; None - видео не
    открылось."""
    import attempts_v2
    if not os.path.exists(path):
        return None
    if model is None:
        model = attempts_v2._get_model()
    r = _clip_profile(path, roi, model, None, rate, start, end)
    if (r is None or r.get('boat2') is None) and roi:
        r2 = _clip_profile(path, None, model, None, rate, start, end)
        if r2 is not None and r2.get('boat2') is not None:
            r = r2
    if r is None and start is None:
        return None
    return r['boat2'] if r is not None and r.get('boat2') is not None else boat2_none()
