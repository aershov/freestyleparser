"""Отдельная попытка на каждого атлета, когда на споте их несколько.

Без torch/ultralytics: на вход - уже найденные YOLO рамки сэмпла, на выход -
готовые попытки (track) с началом и концом. Обвязка с YOLO, ROI и
сохранением - в splitter._MultiDetector.

Кейсы, ради которых это сделано:
1. A катается, заходит B, какое-то время вместе, A уходит, B остаётся -
   попытка A и попытка B (пересекаются по времени).
2. A катается, B заходит и уходит, A остаётся - попытка A целиком и
   короткая попытка B внутри неё.
3. A уходит, B сразу заходит без паузы (в кадре всё время один) -
   разрыв по смене цвета (лодка/шлем/жилет), иначе это была бы одна попытка.

Атлет («юнит») = рамка человека вместе с перекрывающими её лодками; лодка
без человека (переворот, атлет под водой) - отдельный юнит. Юниты
сопоставляются с треками по положению и цвету; каждый трек - своя машина
состояний, повторяющая логику одиночного детектора (debounce по окну
детекций, сила сигнала по движению рамки, закрытие после паузы).
Цвет - только гистограмма оттенка, никаких данных о личности.
"""
from collections import deque

import numpy as np

HUE_BINS = 18
# пиксель «цветной», если насыщенность и яркость выше порогов (вода в
# брызгах, небо и тени - серые и в цвет не идут)
COLOR_MIN_S = 80
COLOR_MIN_V = 60
# доля цветных пикселей в рамке, с которой цвет юнита считается надёжным
COLOR_MIN_MASS = 0.08
# сколько надёжных наблюдений нужно треку, чтобы его цвет учитывался
COLOR_MIN_OBS = 2
# расстояние гистограмм (1 - пересечение), выше которого это другой атлет
COLOR_SPLIT = 0.6
# скорость обновления цвета трека
COLOR_ALPHA = 0.3
# макс. прыжок центра атлета между соседними сэмплами (доля кадра), дальше
# - это другой атлет: старый трек получает пропуск, юнит - новый трек.
# Без исключений для «одного юнита и одного трека»: иначе ждущий в улове
# подхватывает попытку только что смытого атлета (00011 ~124 с). 0.3, а не
# 0.25: катающийся у камеры смещается до ~0.28 за сэмпл (00011 ~52 с)
JUMP_GATE = 0.3
# крупный атлет у камеры смещается в кадре больше: допустимый прыжок -
# не меньше его высоты (00011 ~345 с: 0.54 кадра, прыжок 0.35)
JUMP_REL_SIZE = 1.0
# за каждый сэмпл, где трек не видели вовсе, допуск прыжка растёт на
# столько своих величин: за невидимую секунду в брызгах атлет уезжает
# дальше (луп, 00011 ~613 с: прыжок 0.31 после пропуска)
JUMP_GROW_PER_MISS = 1.0
# Открытая попытка первой забирает атлета в зоне входа (брызги) - только
# если её атлет пропал недавно. Не видно дольше (смыло, ушёл за край) -
# вошедший в зону из улова атлет достаётся ближайшему треку, то есть
# его собственному: иначе попытка Комарова «продолжалась» попыткой
# следующего атлета (2026-08-25, 00022 842-856 с, разметка #170).
PRIORITY_LOST_SEC = 1.0
# атлет (юнит с человеком) не продолжает трек, если высота рамки отличается
# от медианной высоты трека больше чем во столько раз, а меньший из двух -
# вне зоны входа: крупный катающийся не подхватывает трек мелкого ждущего
# в улове и наоборот (00011 ~119, ~130, ~238 с)
SIZE_JUMP = 2.5
# лодка прикрепляется к человеку, если перекрывает его рамку на эту долю
BOAT_ATTACH = 0.2
# лодка/весло (boat/surfboard) без пересечения с человеком прикрепляется к
# ближайшему человеку, если центры ближе этой доли кадра; юнит из одной
# лодки рядом с живым треком (на том же расстоянии) - часть этого трека
BOAT_NEAR = 0.2
# две рамки person, где меньшая лежит внутри большей на эту долю своей
# площади, - один атлет (YOLO часто даёт на катающемся вложенные рамки:
# целиком и по пояс)
PERSON_NEST = 0.6
# штраф превью за сэмпл, где в кадре есть другие атлеты
THUMB_CROWD_PENALTY = 1.0
# превью: момент, где человек атлета виден (а не одна лодка в воздухе при
# лупе, когда сам атлет под водой)
THUMB_NO_PERSON_PENALTY = 0.5

# --- очередь в улове ---
# Когда попытка уже открыта, новый трек открывает ДОПОЛНИТЕЛЬНУЮ попытку,
# только если он сопоставим с катающимся («главным» - самым крупным
# открытым треком): медианная высота рамки не меньше ACTIVE_REL_SIZE от
# высоты главного и центр не выше центра главного больше чем на
# ACTIVE_MAX_DY (доля высоты ROI). Мелкие и дальние (ожидающие в улове)
# попытку не открывают, но трекаются: заехав в бочку и став крупными,
# откроют её с этого момента.
ACTIVE_REL_SIZE = 0.7
ACTIVE_MAX_DY = 0.2
# по скольким последним наблюдениям трека считается медиана высоты/положения
SIZE_WINDOW = 3


# --- фильтр слишком мелких/крупных (параметр size_filter, оба режима) ---
# Страховка: типичный размер атлета - медиана высот рамок атлетов в
# открытых попытках и в зоне входа по последним SIZE_HISTORY наблюдениям
# (общая на весь прогон дня: камера та же). Пока наблюдений меньше
# SIZE_MIN_OBS, фильтр не действует. Атлет меньше SIZE_MIN_REL или больше
# SIZE_MAX_REL от типичного отбрасывается до трекинга: совсем дальние за
# спотом (попали в ROI из-за ракурса) и проходящие у камеры. Границы
# широкие: кто на споте, решает зона входа, а не размер.
SIZE_MIN_OBS = 15
SIZE_HISTORY = 200
SIZE_MIN_REL = 0.33
SIZE_MAX_REL = 3.0


class SizeModel:
    """Типичная высота рамки атлета (доля высоты кадра анализа)."""

    def __init__(self):
        self.obs = deque(maxlen=SIZE_HISTORY)
        self.total = 0

    def add(self, h):
        if h > 0:
            self.obs.append(float(h))
            self.total += 1

    def typical(self):
        if len(self.obs) < SIZE_MIN_OBS:
            return None
        return float(np.median(self.obs))

    def seed(self, typical):
        """Стартовое значение из прошлого скана (processing.yaml дня): фильтр
        действует сразу, новые наблюдения постепенно его вытесняют."""
        if typical and typical > 0:
            for _ in range(SIZE_MIN_OBS):
                self.obs.append(float(typical))

    def accepts(self, h):
        typ = self.typical()
        return typ is None or SIZE_MIN_REL * typ <= h <= SIZE_MAX_REL * typ


# --- зона входа (необязательный многоугольник внутри ROI: сама бочка/пена) ---
# Попытку открывает только атлет, чья лодка (низ-центр рамки атлета) побывала
# в зоне входа; дальше он ведётся по всей ROI (петли, вылеты). Ждущие в
# улове и проплывающие мимо зону не задевают. Без зоны - вся ROI.
# Трек открытой попытки не продолжает юнит вне зоны, который во столько раз
# меньше трека (ждущий в улове подхватывает трек смытого атлета).
TAKEOVER_REL_SIZE = 0.5
# атлета в открытой попытке не видно совсем (брызги, переворот - лодку
# YOLO находит не сразу): попытка держится не меньше стольких секунд, а не
# паузу; видно вне зоны (смыло в улово) - закрывается после паузы
HOLD_UNSEEN_SEC = 4.0
# виден вне зоны входа - держится так же (луп/переворот уносит лодку за
# край нарисованной зоны, 00011 ~614 с), КРОМЕ случая, когда атлет вне зоны
# почти стоит: сдвиг центра меньше STILL_SHIFT кадра за сэмпл STILL_SAMPLES
# сэмплов подряд - сел в улово/ждёт, закрывается через обычную паузу.
# Один сэмпл на месте - ещё нет: атлет замирает на краю перед заездом
# (00011 ~339 с)
STILL_SHIFT = 0.05
STILL_SAMPLES = 2


def hold_samples(min_pause, rate):
    """Сколько сэмплов держать попытку, пока атлета не видно совсем или он
    вне зоны и движется."""
    return max(1, max(min_pause, HOLD_UNSEEN_SEC) * rate)


def point_in_polygon(x, y, poly):
    """Точка внутри многоугольника (луч вправо, чётность пересечений)."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xc:
                inside = not inside
    return inside


def boat_point(box):
    """Точка лодки атлета - низ-центр рамки юнита."""
    return (box[0] + box[2]) / 2.0, box[3]


def export_learned(size_model):
    """Выученное за скан -> dict для processing.yaml ({} - нечего хранить)."""
    out = {}
    if size_model is not None and size_model.typical() is not None:
        out['size'] = round(size_model.typical(), 4)
    return out


def has_person(unit):
    """Юнит с человеком? Синтетические юниты без поля person_box - да."""
    return unit.get('person_box', True) is not None


def hue_hist(crop_hsv):
    """HSV-кроп -> (нормированная гистограмма оттенка, доля цветных
    пикселей). (None, 0.0) - пустой кроп."""
    if crop_hsv is None or crop_hsv.size == 0:
        return None, 0.0
    h = crop_hsv[..., 0]
    s = crop_hsv[..., 1]
    v = crop_hsv[..., 2]
    sel = (s >= COLOR_MIN_S) & (v >= COLOR_MIN_V)
    mass = float(sel.mean())
    if not sel.any():
        return None, mass
    # OpenCV: H в 0..179
    bins = np.bincount((h[sel].astype(np.int32) * HUE_BINS // 180).clip(0, HUE_BINS - 1),
                       minlength=HUE_BINS).astype(np.float64)
    return bins / bins.sum(), mass


def color_distance(h1, h2):
    """1 - пересечение гистограмм: 0 - одинаковый цвет, 1 - ничего общего.
    Соседние корзины оттенка частично засчитываются (освещение сдвигает
    оттенок на корзину)."""
    if h1 is None or h2 is None:
        return None
    sm1 = 0.5 * h1 + 0.25 * (np.roll(h1, 1) + np.roll(h1, -1))
    sm2 = 0.5 * h2 + 0.25 * (np.roll(h2, 1) + np.roll(h2, -1))
    return float(1.0 - np.minimum(sm1, sm2).sum())


def _overlap_frac(a, b):
    """Доля площади a, перекрытая b."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    return iw * ih / area


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _center_dist(a, b, size):
    """Расстояние между центрами рамок в долях кадра (size = (w, h);
    None - рамки уже нормированы)."""
    w, h = size if size else (1.0, 1.0)
    ax, ay = (a[0] + a[2]) / 2.0 / w, (a[1] + a[3]) / 2.0 / h
    bx, by = (b[0] + b[2]) / 2.0 / w, (b[1] + b[3]) / 2.0 / h
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def group_units(dets, size=None):
    """Детекции сэмпла -> юниты (атлеты).

    dets: [{'box': (x1,y1,x2,y2), 'conf': float, 'cls': 'person'|'boat'|...}].
    size: (ширина, высота) кадра для BOAT_NEAR; None - рамки нормированы.
    Каждый человек - свой юнит (двое рядом не сливаются), кроме вложенных
    рамок (PERSON_NEST) - это один атлет; лодка
    прикрепляется к человеку, которого перекрывает сильнее всего; без
    перекрытия - к ближайшему человеку в пределах BOAT_NEAR (рамка юнита
    при этом не растёт - лодка может быть чужой), иначе становится
    отдельным юнитом. Юнит: {'box', 'conf', 'person_box', 'members' -
    вошедшие в него детекции}."""
    persons = [d for d in dets if d['cls'] == 'person']
    others = [d for d in dets if d['cls'] != 'person']
    units = []
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
    for p in sorted(persons, key=lambda d: -area(d['box'])):
        host = next((u for u in units
                     if _overlap_frac(p['box'], u['person_box']) >= PERSON_NEST), None)
        if host is not None:
            host['conf'] = max(host['conf'], p['conf'])
            host['members'].append(p)
            continue
        units.append({'box': list(p['box']), 'conf': p['conf'], 'person_box': p['box'],
                      'members': [p]})
    for o in others:
        best, best_f = None, BOAT_ATTACH
        for u in units:
            if u['person_box'] is None:
                continue
            f = max(_overlap_frac(u['person_box'], o['box']),
                    _overlap_frac(o['box'], u['person_box']))
            if f >= best_f:
                best, best_f = u, f
        if best is not None:
            b = best['box']
            best['box'] = [min(b[0], o['box'][0]), min(b[1], o['box'][1]),
                           max(b[2], o['box'][2]), max(b[3], o['box'][3])]
            best['conf'] = max(best['conf'], o['conf'])
            best['members'].append(o)
            continue
        near, near_d = None, BOAT_NEAR
        for u in units:
            if u['person_box'] is None:
                continue
            d = _center_dist(u['person_box'], o['box'], size)
            if d < near_d:
                near, near_d = u, d
        if near is not None:
            near['conf'] = max(near['conf'], o['conf'])
            near['members'].append(o)
        else:
            # лодка без человека: одна лодка рядом с другой - один юнит
            merged = None
            for u in units:
                if u['person_box'] is None and iou(u['box'], o['box']) > 0.3:
                    merged = u
                    break
            if merged is None:
                units.append({'box': list(o['box']), 'conf': o['conf'],
                              'person_box': None, 'members': [o]})
            else:
                merged['conf'] = max(merged['conf'], o['conf'])
                merged['members'].append(o)
    return units


class Track:
    """Один атлет на споте и его попытка."""

    _next_id = 1

    def __init__(self, window_size):
        self.id = Track._next_id
        Track._next_id += 1
        self.det_window = deque(maxlen=window_size)
        self.bbox_history = deque(maxlen=window_size)
        self.in_attempt = False
        self.start_time = None
        self.misses = 0           # подряд сэмплов без (сильной) детекции
        # подряд сэмплов попытки без сильной детекции в зоне входа (вне
        # зоны или не видно) - по нему попытка закрывается
        self.away = 0
        self.seen_now = False     # юнит сопоставлен в этом сэмпле
        self.unseen = 0           # подряд сэмплов, где трек не видели вовсе
        self.still = 0            # подряд сэмплов вне зоны почти на месте
        self.in_zone = False      # лодка в зоне входа (последнее наблюдение)
        self.prev_seen_t = None   # прошлый сэмпл, если трек в нём был виден
        self.last_seen_t = None
        # первый сэмпл текущего непрерывного пребывания в зоне; начало
        # попытки - сэмпл подхода перед ним (если трек был виден) или он сам
        self.entry_t = None
        self.approach_t = None
        self.last_zone_t = None   # последний сэмпл в зоне - конец попытки
        self.last_box = None      # нормированная рамка последнего юнита
        self.color = None
        self.color_obs = 0
        # высота и центр по y последних наблюдений - «главный» против очереди
        self.heights = deque(maxlen=max(window_size, SIZE_WINDOW))
        self.cys = deque(maxlen=max(window_size, SIZE_WINDOW))
        # превью и данные для AttemptInfo
        self.thumb_score = None
        self.thumb_t = None
        self.thumb_box = None    # рамка атлета (нормированная) на кадре превью
        self.thumb_frame = None
        self.person_bbox = None   # в пикселях сэмпла
        self.person_frame = None
        self.best_frame = None

    @property
    def center(self):
        b = self.last_box
        return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)

    def med_height(self):
        return float(np.median(self.heights)) if self.heights else 0.0

    def med_cy(self):
        return float(np.median(self.cys)) if self.cys else 0.5

    def color_known(self):
        return self.color is not None and self.color_obs >= COLOR_MIN_OBS

    def update_color(self, hist, mass):
        if hist is None or mass < COLOR_MIN_MASS:
            return
        if self.color is None:
            self.color = hist.copy()
        else:
            self.color = (1 - COLOR_ALPHA) * self.color + COLOR_ALPHA * hist
        self.color_obs += 1

    def strength(self):
        """Сила сигнала по движению рамки и дрейфу уверенности - как в
        одиночном детекторе (splitter._Detector)."""
        if len(self.bbox_history) < 2:
            return 0.0
        ious, drifts = [], []
        for i in range(1, len(self.bbox_history)):
            prev, curr = self.bbox_history[i - 1], self.bbox_history[i]
            ious.append(iou(prev[0:4], curr[0:4]))
            drifts.append(abs(curr[4] - prev[4]))
        avg_iou = sum(ious) / len(ious)
        avg_drift = sum(drifts) / len(drifts)
        return (1.0 - avg_iou) * 0.7 + min(avg_drift * 10, 1.0) * 0.3


class MultiAthleteTracker:
    """Треки атлетов над потоком сэмплов.

    step(t, units) принимает юниты сэмпла с полями box (нормированная рамка
    0..1), conf, color (гистограмма или None), mass и необязательными
    pixel_box/person_box_px/frame; возвращает (закрытые треки, события).
    Закрытый трек: start_time, end_time и поля превью."""

    def __init__(self, rate, min_pause, min_strength, window_size, zone=False):
        self.rate = rate
        # задана ли зона входа (юниты несут in_zone); без неё зона = вся
        # ROI, конец попытки - момент закрытия (как раньше)
        self.zone = zone
        self.min_pause = min_pause
        self.min_strength = min_strength
        self.window_size = window_size
        self.pause_samples = max(1, min_pause * rate)
        self.hold_samples = hold_samples(min_pause, rate)
        self.tracks = []
        # последняя закрытая попытка: новый старт того же (по цвету) атлета
        # раньше min_pause после неё не допускается - как в одиночном режиме
        self.last_closed = None   # (end_time, color или None)

    # --- сопоставление ---

    def _compatible(self, track, unit):
        # цвет - только у юнитов с человеком (отдельная лодка/весло - нет)
        if not has_person(unit) or not track.color_known() or unit.get('color') is None \
                or unit.get('mass', 0.0) < COLOR_MIN_MASS:
            return True, 0.0
        d = color_distance(track.color, unit['color'])
        return d <= COLOR_SPLIT, d

    def _takeover(self, tr, unit):
        """Юнит вне зоны входа вдвое меньше трека открытой попытки - это не
        тот же атлет (смытого подхватил ждущий в улове), а другой."""
        if not self.zone or not tr.in_attempt or unit.get('in_zone', True):
            return False
        h = unit['box'][3] - unit['box'][1]
        return h <= TAKEOVER_REL_SIZE * tr.med_height()

    @staticmethod
    def _jump_gate(tr):
        """Допуск прыжка центра: не меньше JUMP_GATE и роста атлета, растёт
        с каждым сэмплом, где трек не видели."""
        base = max(JUMP_GATE, JUMP_REL_SIZE * tr.med_height())
        return base * (1.0 + JUMP_GROW_PER_MISS * tr.unseen)

    @staticmethod
    def _size_jump(tr, unit):
        """Рост атлета изменился скачком, и меньший из двух вне зоны входа -
        это другой атлет (ждущий в улове). В зоне рост меняется из-за
        брызг (видна только верхняя часть) - это тот же атлет (2026-08-25,
        00022 ~182 с)."""
        th = tr.med_height()
        uh = unit['box'][3] - unit['box'][1]
        if not has_person(unit) or th <= 0 or uh <= 0:
            return False
        smaller_in_zone = unit.get('in_zone', True) if uh < th else tr.in_zone
        if smaller_in_zone:
            return False
        return max(th, uh) / min(th, uh) > SIZE_JUMP

    def _match(self, units):
        """Жадное сопоставление юнитов с живыми треками -> {unit_idx: track};
        None - юнит-лодка поглощён соседним атлетом (нового трека нет).
        Сначала юниты с человеком; юнит из одной лодки/весла рядом
        (BOAT_NEAR) с человеком сэмпла или с живым треком - часть этого
        атлета, иначе (переворот, атлет под водой) сопоставляется как обычно."""
        live = [tr for tr in self.tracks if tr.last_box is not None]
        used_t, out = set(), {}

        def greedy(idx):
            pairs = []
            for ti, tr in enumerate(live):
                if ti in used_t:
                    continue
                for ui in idx:
                    u = units[ui]
                    ok, cd = self._compatible(tr, u)
                    if not ok:
                        continue
                    pd = _center_dist(u['box'], tr.last_box, None)
                    if pd > self._jump_gate(tr) \
                            or self._takeover(tr, u) or self._size_jump(tr, u):
                        continue
                    # открытая попытка первой забирает атлета в зоне входа:
                    # иначе в брызгах его перехватывает соседний трек без
                    # попытки (лодка/ждущий рядом) и попытка рвётся
                    # (00022 ~182 с)
                    first = 0 if tr.in_attempt and u.get('in_zone', True) \
                        and tr.unseen <= PRIORITY_LOST_SEC * self.rate else 1
                    pairs.append((first, pd + 0.5 * cd, ti, ui))
            pairs.sort()
            used_u = set()
            for _first, _cost, ti, ui in pairs:
                if ti in used_t or ui in used_u:
                    continue
                used_t.add(ti)
                used_u.add(ui)
                out[ui] = live[ti]

        persons = [ui for ui, u in enumerate(units) if has_person(u)]
        greedy(persons)
        rest = []
        for ui, u in enumerate(units):
            if has_person(u):
                continue
            if any(_center_dist(units[pi]['box'], u['box'], None) < BOAT_NEAR
                   for pi in persons):
                out[ui] = None
                continue
            # как и у атлетов: лодку в зоне первой забирает открытая попытка
            first = 0 if u.get('in_zone', True) else 1
            near = sorted((0 if first == 0 and tr.in_attempt else 1,
                           _center_dist(tr.last_box, u['box'], None), ti)
                          for ti, tr in enumerate(live))
            near = [(d, ti) for _f, d, ti in near if d < BOAT_NEAR]
            if not near:
                rest.append(ui)
                continue
            free = [x for x in near if x[1] not in used_t]
            if free:
                ti = free[0][1]
                used_t.add(ti)
                out[ui] = live[ti]
            else:
                out[ui] = None
        greedy(rest)
        return out

    # --- шаг ---

    def step(self, t, units):
        matched = self._match(units)
        crowd = len(units) > 1
        seen = set()
        for ui, u in enumerate(units):
            if ui in matched and matched[ui] is None:
                continue  # лодка у занятого трека - часть его атлета
            tr = matched.get(ui)
            if tr is None and u.get('fragment'):
                continue  # обрывок (вне фильтра размера) - только продолжение
            if tr is None:
                tr = Track(self.window_size)
                self.tracks.append(tr)
            seen.add(tr.id)
            self._observe(tr, t, u, crowd)
        closed, events = [], []
        for tr in list(self.tracks):
            if tr.id not in seen:
                tr.det_window.append(0)
                tr.misses += 1
                tr.seen_now = False
                tr.unseen += 1
                tr.still = 0
                tr.in_zone = False
                tr.prev_seen_t = None
                tr.entry_t = None
            strong_in_zone = tr.seen_now and tr.misses == 0 and tr.in_zone
            tr.away = 0 if strong_in_zone else tr.away + 1
            # стоит вне зоны (улово) - пауза; не видно или движется вне
            # зоны (луп, переворот за краем зоны) - дольше
            if tr.in_attempt and tr.away >= self.pause_samples \
                    and (tr.still >= STILL_SAMPLES or tr.away >= self.hold_samples):
                tr.in_attempt = False
                # с зоной - последний сэмпл в зоне (а не момент закрытия)
                tr.end_time = tr.last_zone_t if self.zone and tr.last_zone_t else t
                self.tracks.remove(tr)
                self.last_closed = (t, tr.color if tr.color_known() else None)
                closed.append(tr)
                events.append(('end', tr))
            elif not tr.in_attempt and tr.misses >= self.pause_samples:
                self.tracks.remove(tr)  # так и не стал попыткой
            elif not tr.in_attempt and tr.id in seen and self._can_start(tr, t):
                tr.in_attempt = True
                tr.away = 0
                # начало - сэмпл подхода перед входом в зону (или вход)
                tr.start_time = tr.approach_t if tr.approach_t is not None else t
                events.append(('start', tr))
        return closed, events

    def _observe(self, tr, t, u, crowd):
        box = u['box']
        if not u.get('in_zone', True) and tr.last_box is not None \
                and _center_dist(box, tr.last_box, None) < STILL_SHIFT:
            tr.still += 1
        else:
            tr.still = 0
        tr.last_box = box
        tr.seen_now = True
        tr.unseen = 0
        tr.in_zone = bool(u.get('in_zone', True))
        if tr.in_zone:
            if tr.entry_t is None:
                tr.entry_t = t
                tr.approach_t = tr.prev_seen_t if tr.prev_seen_t is not None else t
            tr.last_zone_t = t
        else:
            tr.entry_t = None
        tr.prev_seen_t = t
        tr.last_seen_t = t
        tr.bbox_history.append((box[0], box[1], box[2], box[3], u['conf']))
        tr.heights.append(box[3] - box[1])
        tr.cys.append((box[1] + box[3]) / 2.0)
        if has_person(u):
            tr.update_color(u.get('color'), u.get('mass', 0.0))
        thr = self.min_strength * 0.3 if tr.in_attempt else self.min_strength
        strong = tr.strength() >= thr
        tr.det_window.append(1 if strong else 0)
        tr.misses = 0 if strong else tr.misses + 1
        if u.get('person_box_px') is not None:
            tr.person_bbox = u['person_box_px']
        elif tr.person_bbox is None and u.get('pixel_box') is not None:
            tr.person_bbox = u['pixel_box']
        frame = u.get('frame')
        if frame is not None and u.get('pixel_box') is not None:
            x1, y1, x2, y2 = map(int, u['pixel_box'])
            tr.person_frame = frame[y1:y2, x1:x2]
            if tr.best_frame is None:
                tr.best_frame = frame
        # превью: атлет ближе всего к центру ROI, по возможности один в кадре
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        rc = u.get('roi_center', (0.5, 0.5))
        score = ((cx - rc[0]) ** 2 + (cy - rc[1]) ** 2) ** 0.5
        if crowd:
            score += THUMB_CROWD_PENALTY
        if not has_person(u):
            score += THUMB_NO_PERSON_PENALTY
        if tr.thumb_score is None or score < tr.thumb_score:
            tr.thumb_score = score
            tr.thumb_t = t
            tr.thumb_box = tuple(box)
            if frame is not None:
                tr.thumb_frame = frame
                tr.best_frame = frame

    def _can_start(self, tr, t):
        if len(tr.det_window) < self.window_size or not all(tr.det_window):
            return False
        if self.last_closed is not None:
            end, color = self.last_closed
            same = True
            if color is not None and tr.color_known():
                same = color_distance(color, tr.color) <= COLOR_SPLIT
            if same and t - end < self.min_pause:
                return False
        if tr.entry_t is None:
            return False  # не в зоне входа: ждёт в улове / проплывает мимо
        if self.zone:
            return True   # в зоне входа - на споте, очередь не при чём
        return self._comparable_to_lead(tr)

    def _comparable_to_lead(self, tr):
        """Нет открытых попыток - можно (как раньше). Иначе - только если
        трек сопоставим с главным: не мелкий и не выше его (очередь в улове)."""
        others = [o for o in self.open_tracks() if o is not tr]
        if not others:
            return True
        lead = max(others, key=lambda o: o.med_height())
        if tr.med_height() < ACTIVE_REL_SIZE * lead.med_height():
            return False
        return tr.med_cy() >= lead.med_cy() - ACTIVE_MAX_DY

    def open_tracks(self):
        return [tr for tr in self.tracks if tr.in_attempt]

    def finish(self, end_time):
        """Закрывает все открытые попытки на конце файла/диапазона."""
        out = []
        for tr in self.open_tracks():
            tr.in_attempt = False
            tr.end_time = end_time
            out.append(tr)
        self.tracks = []
        return out
