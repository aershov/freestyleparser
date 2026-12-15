"""Отдельная попытка на каждого атлета: трекер на синтетических детекциях.
Шаг скана 1 с, пауза 2 с, окно подтверждения 2 сэмпла (как по умолчанию)."""
import numpy as np
import pytest

import multi_athlete as M
from utils import zones_duplicate

RED, BLUE = 0, 12  # корзины оттенка


def _hist(b):
    h = np.zeros(M.HUE_BINS)
    h[b] = 1.0
    return h


def _unit(t, x, y=0.5, color=None, hh=0.08):
    """Атлет «болтается» в бочке: рамка сдвигается каждый сэмпл -> сила
    сигнала выше порога (как у живого атлета, а не у стоящего на берегу)."""
    k = (int(t) * 7) % 5  # разное положение у любых двух соседних сэмплов
    cx = x + 0.03 * (k - 2)
    return {'box': (cx - 0.06, y - hh, cx + 0.06, y + hh),
            'conf': 0.6 + 0.03 * k,
            'color': _hist(color) if color is not None else None,
            'mass': 0.3 if color is not None else 0.0}


def run(timeline, duration):
    """timeline(t) -> список (x, color[, y, hh]) атлетов в кадре;
    -> [(start, end)]."""
    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2)
    out = []
    for t in range(duration):
        units = [_unit(t, a[0], color=a[1], y=a[2] if len(a) > 2 else 0.5,
                       hh=a[3] if len(a) > 3 else 0.08) for a in timeline(t)]
        closed, _ev = tr.step(float(t), units)
        out += [(c.start_time, c.end_time) for c in closed]
    out += [(c.start_time, c.end_time) for c in tr.finish(float(duration))]
    return sorted(out)


def test_single_athlete_one_attempt():
    att = run(lambda t: [(0.5, RED)] if 5 <= t < 40 else [], 60)
    assert len(att) == 1
    s, e = att[0]
    assert 5 <= s <= 7 and 40 <= e <= 43


def test_single_athlete_short_dropouts_do_not_split():
    """Переворот / брызги: атлет пропадает на сэмпл - попытка не рвётся."""
    att = run(lambda t: [(0.5, RED)] if 5 <= t < 40 and t % 7 else [], 60)
    assert len(att) == 1


def test_single_athlete_without_color():
    """Тусклая лодка без надёжного цвета: работает по положению."""
    att = run(lambda t: [(0.5, None)] if 5 <= t < 40 else [], 60)
    assert len(att) == 1


def test_case1_second_joins_first_leaves():
    """A 5..40, B заходит в 30 и остаётся до 70: две пересекающиеся попытки."""
    def tl(t):
        units = []
        if 5 <= t < 40:
            units.append((0.3, RED))
        if 30 <= t < 70:
            units.append((0.7, BLUE))
        return units
    att = run(tl, 90)
    assert len(att) == 2
    (sa, ea), (sb, eb) = att
    assert sa <= 7 and 40 <= ea <= 43
    assert 30 <= sb <= 32 and 70 <= eb <= 73


def test_case1_same_color_by_position():
    """Одинаковые лодки: разделение по положению."""
    def tl(t):
        units = []
        if 5 <= t < 40:
            units.append((0.25, None))
        if 30 <= t < 70:
            units.append((0.75, None))
        return units
    att = run(tl, 90)
    assert len(att) == 2


def test_case2_visitor_inside():
    """A 5..60, B заходит в 20 и уходит в 35: попытка A целиком + B внутри."""
    def tl(t):
        units = []
        if 5 <= t < 60:
            units.append((0.3, RED))
        if 20 <= t < 35:
            units.append((0.7, BLUE))
        return units
    att = run(tl, 80)
    assert len(att) == 2
    (sa, ea), (sb, eb) = att
    assert sa <= 7 and 60 <= ea <= 63
    assert 20 <= sb <= 22 and 35 <= eb <= 38


def test_case3_handover_without_pause():
    """A до 30, B с 30 без паузы (в кадре всё время один), другой цвет."""
    def tl(t):
        if 5 <= t < 30:
            return [(0.5, RED)]
        if 30 <= t < 60:
            return [(0.5, BLUE)]
        return []
    att = run(tl, 80)
    assert len(att) == 2
    (sa, ea), (sb, eb) = att
    assert ea <= 33 and 30 <= sb <= 32 and eb >= 60


def test_case3_same_color_stays_one():
    """Смена без паузы при одинаковом цвете не различима - одна попытка
    (как было до разделения)."""
    def tl(t):
        if 5 <= t < 60:
            return [(0.5, RED)]
        return []
    assert len(run(tl, 80)) == 1


RIDER = dict(y=0.6, hh=0.15)   # катающийся в бочке: крупный, ближе к камере
QUEUE = dict(y=0.12, hh=0.04)  # ожидающие в улове: мелкие, у верхней кромки


def test_queue_in_eddy_does_not_add_attempts():
    """Катается один, за ним в улове 3 подгребающих - одна попытка."""
    def tl(t):
        units = []
        if 5 <= t < 40:
            units.append((0.5, RED, RIDER['y'], RIDER['hh']))
        if 8 <= t < 35:
            units += [(x, BLUE, QUEUE['y'], QUEUE['hh']) for x in (0.2, 0.5, 0.8)]
        return units
    att = run(tl, 60)
    assert len(att) == 1
    s, e = att[0]
    assert s <= 7 and 40 <= e <= 43


def test_queue_athlete_takes_over_without_pause():
    """B ждёт в улове, пока катается A; A уходит, B сразу заезжает -
    две попытки."""
    def tl(t):
        units = []
        if 5 <= t < 30:
            units.append((0.5, RED, RIDER['y'], RIDER['hh']))
        if 10 <= t < 30:
            units.append((0.8, BLUE, QUEUE['y'], QUEUE['hh']))
        if 30 <= t < 60:
            units.append((0.5, BLUE, RIDER['y'], RIDER['hh']))
        return units
    att = run(tl, 80)
    assert len(att) == 2
    (sa, ea), (sb, eb) = att
    assert sa <= 7 and ea <= 33
    assert 30 <= sb <= 32 and eb >= 60


def test_boat_near_person_is_same_athlete():
    """Лодка рядом с человеком без пересечения (YOLO нашёл её отдельно) -
    не второй атлет: ни в группировке, ни в трекере."""
    dets = [{'box': (0.40, 0.40, 0.50, 0.55), 'conf': 0.8, 'cls': 'person'},
            {'box': (0.52, 0.50, 0.62, 0.58), 'conf': 0.5, 'cls': 'boat'}]
    assert len(M.group_units(dets)) == 1
    dets_px = [{'box': (400, 200, 500, 275), 'conf': 0.8, 'cls': 'person'},
               {'box': (520, 250, 620, 290), 'conf': 0.5, 'cls': 'surfboard'}]
    assert len(M.group_units(dets_px, (1000, 500))) == 1

    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2)
    out = []
    for t in range(50):
        if not 5 <= t < 40:
            out += tr.step(float(t), [])[0]
            continue
        person = _unit(t, 0.5, color=RED)
        k = (t * 3) % 4
        boat = {'box': (0.52 + 0.02 * k, 0.50, 0.60 + 0.02 * k, 0.56), 'conf': 0.5,
                'color': _hist(BLUE), 'mass': 0.3, 'person_box': None}
        out += tr.step(float(t), [person, boat])[0]
        assert len(tr.tracks) == 1
    out += tr.finish(50.0)
    assert len(out) == 1


def test_static_person_is_not_attempt():
    """Стоящий в области (берег, ожидание) без движения - не попытка."""
    def tl(t):
        return [(0.9, None)]
    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2)
    for t in range(30):
        u = {'box': (0.85, 0.4, 0.95, 0.6), 'conf': 0.6, 'color': None, 'mass': 0}
        closed, _ = tr.step(float(t), [u])
        assert not closed
    assert tr.finish(30.0) == []


def test_group_units_attaches_boat_to_person():
    dets = [{'box': (10, 10, 30, 40), 'conf': 0.8, 'cls': 'person'},
            {'box': (5, 30, 40, 50), 'conf': 0.5, 'cls': 'boat'},
            {'box': (100, 10, 120, 40), 'conf': 0.7, 'cls': 'person'},
            {'box': (200, 30, 240, 50), 'conf': 0.6, 'cls': 'boat'}]
    units = M.group_units(dets)
    assert len(units) == 3
    assert units[0]['box'] == [5, 10, 40, 50]
    assert units[2]['person_box'] is None


def test_hue_hist_ignores_grey():
    import cv2
    img = np.zeros((10, 10, 3), np.uint8)
    img[:, :5] = (0, 0, 255)      # красный BGR
    img[:, 5:] = (128, 128, 128)  # серая вода
    h, mass = M.hue_hist(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    assert mass == pytest.approx(0.5)
    assert h[0] == pytest.approx(1.0)


@pytest.mark.parametrize('a, b, split, dup', [
    ((10, 50), (40, 90), True, False),   # A и B пересекаются
    ((10, 50), (20, 30), True, False),   # B внутри A
    ((10, 50), (11, 49), True, True),    # пересканирование
    ((10, 50), (40, 90), False, True),   # прежнее правило
    ((10, 20), (20, 30), False, False),  # стык
])
def test_zones_duplicate(a, b, split, dup):
    assert zones_duplicate(*a, *b, split) is dup


# --- _MultiDetector в splitter.py: YOLO - заглушка, кадры - цветные лодки ---

class _T:
    def __init__(self, v):
        self.v = np.array(v, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.v


class _Box:
    def __init__(self, xyxy, cls, conf):
        self.xyxy = [_T(xyxy)]
        self.cls = [_T(cls)]
        self.conf = [_T(conf)]


class _FakeYolo:
    """Отдаёт заранее заданные рамки по порядку вызовов."""
    names = {0: 'person', 8: 'boat'}

    def __init__(self, schedule):
        self.schedule = schedule
        self.i = 0

    def __call__(self, frame, verbose=False):
        boxes = self.schedule[self.i]
        self.i += 1
        return [type('R', (), {'boxes': _Boxes([_Box(b[0], b[2] if len(b) > 2 else 0, b[1])
                                                for b in boxes])})()]


class _Boxes:
    """Как ultralytics.Boxes: каждый обход отдаёт новые объекты рамок
    (id() рамки между обходами не совпадает)."""

    def __init__(self, boxes):
        self._boxes = boxes

    def __iter__(self):
        import copy
        return iter([copy.copy(b) for b in self._boxes])

    def __len__(self):
        return len(self._boxes)


@pytest.fixture
def splitter_mod(monkeypatch):
    import importlib.util
    import os
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=None))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location(
        'splitter_multi_test', os.path.join(root, 'splitter.py'))
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    return sp


def test_multi_detector_two_athletes(splitter_mod):
    """Кейс 1 целиком через _MultiDetector: красный A слева 2..25 с,
    синий B справа 18..45 с. Две попытки, точка продолжения у первой -
    начало ещё идущей попытки B."""
    import cv2
    from utils import DEFAULT_PROCESSING_PARAMS
    H, W = 200, 400
    schedule, frames = [], []
    for t in range(60):
        img = np.full((H, W, 3), 120, np.uint8)
        boxes = []
        k = (t * 7) % 5
        if 2 <= t < 25:
            x = 60 + 6 * k
            cv2.rectangle(img, (x, 80), (x + 50, 130), (0, 0, 230), -1)
            boxes.append(((x, 80, x + 50, 130), 0.6 + 0.03 * k))
        if 18 <= t < 45:
            x = 280 + 6 * k
            cv2.rectangle(img, (x, 80), (x + 50, 130), (230, 0, 0), -1)
            boxes.append(((x, 80, x + 50, 130), 0.6 + 0.03 * k))
        schedule.append(boxes)
        frames.append(img)
    got = []
    det = splitter_mod._MultiDetector(
        _FakeYolo(schedule), None, '/v/a.MTS', analysis_rate=1.0,
        real_duration=60.0, params=dict(DEFAULT_PROCESSING_PARAMS),
        min_strength=0.3, attempt_number=1,
        callback=lambda a: got.append(a) or True, scan_mode=True)
    for t, img in enumerate(frames):
        assert det.process_sample(float(t), img) is not False
    det.finish()
    assert len(got) == 2
    a, b = got
    assert (a.number, b.number) == (1, 2)
    assert a.start <= 4 and 25 <= a.end <= 28
    assert 18 <= b.start <= 20 and 45 <= b.end <= 48
    assert a.resume_pos == b.start
    assert not hasattr(b, 'resume_pos')
    assert a.thumb_t is not None and b.thumb_t is not None
    # рамка атлета на кадре превью (для кропа карточки ленты)
    for x in (a, b):
        assert len(x.thumb_box) == 4 and all(0.0 <= v <= 1.0 for v in x.thumb_box)
        assert x.thumb_box[0] < x.thumb_box[2] and x.thumb_box[1] < x.thumb_box[3]


# --- фильтр слишком мелких/крупных (size_filter), оба режима ---

def test_size_model_learns_then_filters():
    sm = M.SizeModel()
    assert sm.accepts(0.01) and sm.accepts(0.99)  # ещё учится
    for _ in range(M.SIZE_MIN_OBS):
        sm.add(0.25)
    assert sm.typical() == pytest.approx(0.25)
    assert sm.accepts(0.2) and sm.accepts(0.45)
    assert not sm.accepts(0.07)  # далеко за спотом (<0.33 типичного)
    assert not sm.accepts(0.8)   # у камеры


def _scene(spans):
    """spans: [(t0, t1, x, h)] - движущиеся рамки высотой h пикселей
    (кадр 200x400) -> расписание для _FakeYolo."""
    schedule = []
    for t in range(70):
        k = (t * 7) % 5
        boxes = []
        for span in spans:
            t0, t1, x, h = span[:4]
            yb = span[4] if len(span) > 4 else 150  # низ рамки, px
            if t0 <= t < t1:
                bx = x + 6 * k
                boxes.append(((bx, yb - h, bx + max(10, h // 2), yb),
                              0.6 + 0.03 * k))
        schedule.append(boxes)
    return schedule


def _scan(splitter_mod, schedule, split, size_filter, entry_zone=None):
    from utils import DEFAULT_PROCESSING_PARAMS
    got = []
    cls = splitter_mod._MultiDetector if split else splitter_mod._Detector
    det = cls(_FakeYolo(schedule), None, '/v/a.MTS', analysis_rate=1.0,
              real_duration=70.0, params=dict(DEFAULT_PROCESSING_PARAMS),
              min_strength=0.3, attempt_number=1,
              callback=lambda a: got.append((a.start, a.end)) or True, scan_mode=True,
              size_model=M.SizeModel() if size_filter else None,
              entry_zone=entry_zone)
    img = np.full((200, 400, 3), 120, np.uint8)
    for t in range(70):
        assert det.process_sample(float(t), img) is not False
    det.finish()
    return got


# A крупный (40 px = 0.2 кадра) 2..30; потом мелкие за спотом (8 px)
# 36..50; потом проходящий у камеры (150 px) 55..62
FAR_NEAR = [(2, 30, 100, 40), (36, 50, 250, 8), (55, 62, 150, 150)]


@pytest.mark.parametrize('split', [False, True])
def test_size_filter_drops_far_and_near(splitter_mod, split):
    got = _scan(splitter_mod, _scene(FAR_NEAR), split, size_filter=True)
    assert len(got) == 1 and got[0][0] <= 4


@pytest.mark.parametrize('split', [False, True])
def test_size_filter_off_keeps_everyone(splitter_mod, split):
    got = _scan(splitter_mod, _scene(FAR_NEAR), split, size_filter=False)
    assert len(got) == 3


@pytest.mark.parametrize('split', [False, True])
def test_size_filter_does_not_block_before_learning(splitter_mod, split):
    """Первым на споте мелкий атлет - фильтр ещё не знает размер, попытка
    есть."""
    got = _scan(splitter_mod, _scene([(2, 20, 250, 8)]), split, size_filter=True)
    assert len(got) == 1


def test_nested_person_boxes_are_one_athlete():
    """YOLO даёт на катающемся две вложенные рамки person (целиком и по
    пояс) - один атлет; двое рядом - по-прежнему двое."""
    nested = [{'box': (0.30, 0.30, 0.50, 0.80), 'conf': 0.7, 'cls': 'person'},
              {'box': (0.32, 0.30, 0.46, 0.58), 'conf': 0.6, 'cls': 'person'}]
    units = M.group_units(nested)
    assert len(units) == 1 and len(units[0]['members']) == 2
    side = [{'box': (0.30, 0.30, 0.40, 0.60), 'conf': 0.7, 'cls': 'person'},
            {'box': (0.38, 0.30, 0.48, 0.60), 'conf': 0.6, 'cls': 'person'}]
    assert len(M.group_units(side)) == 2


# --- зона входа: попытку открывает только заехавший в бочку ---

def _zunit(t, x, y, zone, hh=RIDER['hh']):
    u = _unit(t, x, y=y, hh=hh)
    u['in_zone'] = zone
    return u


def run_zone(timeline, duration):
    """timeline(t) -> [(x, y, in_zone[, hh])]; трекер с зоной входа ->
    [(start, end)]."""
    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2, zone=True)
    out = []
    for t in range(duration):
        units = [_zunit(t, *a) for a in timeline(t)]
        out += [(c.start_time, c.end_time) for c in tr.step(float(t), units)[0]]
    out += [(c.start_time, c.end_time) for c in tr.finish(float(duration))]
    return sorted(out)


def test_zone_passing_by_does_not_open_attempt():
    """Проплыл через ROI мимо бочки (зону не задел) - попытки нет."""
    assert run_zone(lambda t: [(0.1 + 0.02 * t, 0.3, False)] if 5 <= t < 30 else [], 40) == []


def test_zone_waiter_in_eddy_then_rides_starts_at_approach():
    """Ждёт в улове 5..19 (вне зоны) - попытки нет; заехал в бочку на 20 -
    попытка с сэмпла подхода (19), а не с момента подтверждения."""
    def tl(t):
        if 5 <= t < 20:
            return [(0.5, 0.42, False)]   # у кромки бочки, сдвиг до бочки < JUMP_GATE
        if 20 <= t < 40:
            return [(0.5, RIDER['y'], True)]
        return []
    att = run_zone(tl, 50)
    assert len(att) == 1
    s, e = att[0]
    assert s == 19 and e == 39


def test_zone_first_appearance_inside_zone_is_start():
    att = run_zone(lambda t: [(0.5, RIDER['y'], True)] if 10 <= t < 30 else [], 40)
    assert att == [(10.0, 29.0)]


def test_zone_loop_outside_for_one_sample_keeps_attempt():
    """Петля: один сэмпл лодка над уловом (вне зоны) - попытка не рвётся."""
    def tl(t):
        if 5 <= t < 40:
            return [(0.5, 0.3 if t in (15, 25) else RIDER['y'], t not in (15, 25))]
        return []
    assert len(run_zone(tl, 50)) == 1


def test_zone_washed_out_into_eddy_closes_at_last_in_zone():
    """Смыло и сел в улово, но в ROI (виден) - попытка закрылась, конец -
    последний сэмпл в зоне."""
    def tl(t):
        if 5 <= t < 20:
            return [(0.5, RIDER['y'], True)]
        if 20 <= t < 45:
            return [(0.5, 0.3, False)]
        return []
    att = run_zone(tl, 50)
    assert att == [(5.0, 19.0)]


def test_zone_waiter_does_not_take_over_washed_out_track():
    """00011 ~124 с: A смыло, через сэмпл рядом мелкий ждущий B вне зоны -
    не продолжение A; A закрылась на последнем сэмпле в зоне, B заехав
    в бочку - своя попытка."""
    def tl(t):
        if 5 <= t < 24:
            return [(0.4, RIDER['y'], True)]
        if 25 <= t < 29:
            return [(0.5, 0.35, False, 0.06)]
        if 29 <= t < 50:
            return [(0.5, RIDER['y'], True)]
        return []
    att = run_zone(tl, 60)
    assert len(att) == 2
    (sa, ea), (sb, eb) = att
    assert ea == 23 and 28 <= sb <= 29 and eb == 49


@pytest.mark.parametrize('split', [False, True])
def test_entry_zone_in_both_modes(splitter_mod, split):
    """Кадр 200x400, зона входа - нижняя половина. Каякер у верхней кромки
    36..50 (низ рамки 60 px = 30%) попытку не открывает; катающийся 2..30
    (низ 170 px) - открывает, начало - первое появление."""
    zone = [[0, 50], [100, 50], [100, 100], [0, 100]]
    spans = [(2, 30, 100, 40, 170), (36, 50, 250, 40, 60)]
    got = _scan(splitter_mod, _scene(spans), split, size_filter=False, entry_zone=zone)
    assert len(got) == 1 and got[0][0] <= 2.5
    assert len(_scan(splitter_mod, _scene(spans), split, size_filter=False)) == 2


def test_far_jump_is_another_athlete():
    """Единственный юнит прыгнул через полкадра - не тот же атлет (раньше
    одиночный юнит сопоставлялся с единственным треком на любом расстоянии)."""
    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2)
    tr.step(0.0, [_unit(0, 0.1)])
    first = tr.tracks[0]
    tr.step(1.0, [_unit(1, 0.9)])
    assert first.last_box[0] < 0.3  # старый трек юнит не получил
    assert any(t is not first and t.last_box[0] > 0.7 for t in tr.tracks)


def test_single_mode_size_filter_keeps_fragments_of_accepted_athlete(splitter_mod):
    """«выкл.»: обрывок лодки/весла у катающегося (мелкая рамка рядом с его
    рамкой) - часть атлета, фильтр размера его не режет; одинокая мелкая
    рамка вдали - режет."""
    from utils import DEFAULT_PROCESSING_PARAMS
    sm = M.SizeModel()
    for _ in range(M.SIZE_MIN_OBS):
        sm.add(0.25)
    det = splitter_mod._Detector(
        _FakeYolo([]), None, '/v/a.MTS', analysis_rate=1.0, real_duration=60.0,
        params=dict(DEFAULT_PROCESSING_PARAMS), min_strength=0.3, attempt_number=1,
        callback=lambda a: True, scan_mode=True, size_model=sm)
    person = _Box((100, 100, 150, 150), 0, 0.8)     # 0.25 кадра 200 px
    paddle = _Box((140, 140, 190, 150), 8, 0.5)     # 0.05 - обрывок у атлета
    far = _Box((330, 20, 340, 30), 8, 0.5)          # 0.05 - вдали
    res = [type('R', (), {'boxes': [person, paddle, far]})()]
    allowed, _zone, _units = det._spot_filter(res, 400, 200)
    assert (0, 0) in allowed and (0, 1) in allowed   # person, paddle
    assert (0, 2) not in allowed                     # far


def test_learned_seed_and_export():
    sm = M.SizeModel()
    assert M.export_learned(sm) == {}
    sm.seed(0.22)
    assert sm.typical() == pytest.approx(0.22)   # действует сразу
    assert M.export_learned(sm) == {'size': 0.22}


def test_point_in_polygon():
    sq = [(0, 50), (100, 50), (100, 100), (0, 100)]
    assert M.point_in_polygon(50, 75, sq) and not M.point_in_polygon(50, 30, sq)


def test_process_video_seeds_and_reports_learned(splitter_mod, monkeypatch):
    """process_video: learned - стартовое значение моделей, learned_out -
    выученное (без файлов: пустой прогон отдаёт стартовые значения)."""
    seen = {}

    class Det:
        attempt_number = 1

        def __init__(self, *a, size_model=None, entry_zone=None, **k):
            seen['size'] = size_model.typical()
            seen['zone'] = entry_zone

        def process_sample(self, *_a):
            return None

        def finish(self):
            return None

    import types
    monkeypatch.setattr(splitter_mod, '_Detector', Det)
    monkeypatch.setattr(splitter_mod, '_MultiDetector', Det)
    monkeypatch.setattr(splitter_mod.os.path, 'exists', lambda p: True)
    monkeypatch.setattr(splitter_mod, 'open_capture', lambda p: types.SimpleNamespace(
        isOpened=lambda: True, get=lambda k: 25.0, release=lambda: None))
    monkeypatch.setattr(splitter_mod, '_seek_sample_iter',
                        lambda *a, **k: iter([(0.0, None, 0, 1)]))
    out = {}
    splitter_mod.process_video(['/v/a.MTS'], None, lambda a: True, 1, model=object(),
                               scan_mode=True, log_fn=lambda *a: None,
                               learned={'size': 0.2}, learned_out=out,
                               entry_zone=[[0, 50], [100, 50], [100, 100]])
    assert seen == {'size': pytest.approx(0.2), 'zone': [[0, 50], [100, 50], [100, 100]]}
    assert out == {'size': 0.2}


def test_learned_saved_with_roi_and_reset_on_roi_change(tmp_path):
    """processing.yaml дня: learned сохраняется секцией рядом с roi (прочие
    поля не трогаются) и не используется, если ROI изменился."""
    import yaml
    from types import SimpleNamespace

    from processing_ui import ProcessingBlocksMixin as P
    cfg = tmp_path / 'processing.yaml'
    cfg.write_text(yaml.dump({'processing-config': {'roi_mode': 'polygon', 'x': 1}}))
    app = SimpleNamespace(roi=[(1.0, 2.0), (3.0, 4.0), (5.0, 1.0)], roi_mode='polygon',
                          entry_zone=None,
                          processing_config_file=str(cfg), log=lambda *a: None)
    for name in ('_roi_key', '_zone_key', '_learned_seed', '_store_learned'):
        setattr(app, name, getattr(P, name).__get__(app))
    assert app._learned_seed() is None
    app._store_learned({'size': 0.2})
    saved = yaml.safe_load(cfg.read_text())['processing-config']
    assert saved['x'] == 1 and saved['learned']['size'] == 0.2
    assert app._learned_seed()['size'] == 0.2
    app.entry_zone = [[1.0, 3.0], [3.0, 3.5], [4.0, 2.0]]   # нарисовали зону
    assert app._learned_seed() is None
    app._store_learned({'size': 0.3})
    assert app._learned_seed()['size'] == 0.3
    app.roi = [(1.0, 2.0), (3.0, 4.0), (6.0, 1.0)]   # ROI поправили
    assert app._learned_seed() is None


def test_big_rider_does_not_continue_small_waiter_track():
    """00011 ~119 с: катающийся (0.35 кадра) рядом с треком мелкого
    ждущего (0.08) - не его продолжение, а свой трек."""
    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2, zone=True)
    for t in range(3):
        tr.step(float(t), [_zunit(t, 0.3, 0.35, False, hh=0.04)])
    waiter = tr.tracks[0]
    tr.step(3.0, [_zunit(3, 0.35, 0.45, True, hh=0.17)])
    assert waiter.med_height() < 0.1 and len(tr.tracks) == 2


def test_big_rider_near_camera_jumps_further_than_gate():
    """У камеры атлет высотой 0.5 кадра смещается на 0.35 за сэмпл - тот же
    трек (раньше JUMP_GATE 0.3 рвал попытку, 00011 ~345 с)."""
    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2)
    for t in range(4):
        tr.step(float(t), [_unit(t, 0.5, y=0.6, hh=0.25)])
    first = tr.tracks[0]
    tr.step(4.0, [_unit(4, 0.2, y=0.45, hh=0.25)])
    assert len(tr.tracks) == 1 and tr.tracks[0] is first


def test_jump_after_missed_sample_continues_track():
    """Луп в брызгах (00011 ~613 с): сэмпл атлета не видно, потом он в 0.42
    от прежнего места - тот же трек, попытка не рвётся."""
    def tl(t):
        if 5 <= t < 20:
            return [(0.5, RIDER['y'], True)]
        if t == 20:
            return []
        if 21 <= t < 30:
            return [(0.5 - 0.42, RIDER['y'], True)]
        return []
    assert len(run_zone(tl, 40)) == 1


def test_flip_unseen_for_two_samples_keeps_attempt():
    """Переворот (00011 ~708 с): 2 сэмпла атлета не видно совсем, потом
    перевёрнутая лодка в зоне - попытка та же, конец - на лодке."""
    def tl(t):
        if 5 <= t < 20:
            return [(0.5, RIDER['y'], True)]
        if t in (20, 21):
            return []
        if t in (22, 23):
            return [(0.5, RIDER['y'], True)]
        return []
    assert run_zone(tl, 40) == [(5.0, 23.0)]


def test_seen_out_of_zone_still_closes_after_pause():
    """Смыло в улово и стоит там (сэмплы подряд на месте) - закрытие через
    обычную паузу, не через 4 с; конец - последний сэмпл в зоне. Вернулся
    в зону - уже новая попытка."""
    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2, zone=True)
    out = []
    for t in range(40):
        if 5 <= t < 20 or 23 <= t < 30:
            units = [_zunit(t, 0.5, RIDER['y'], True)]
        elif 20 <= t < 23:
            units = [_zunit(0, 0.5, 0.42, False)]   # стоит: без «болтанки»
        else:
            units = []
        out += [(c.start_time, c.end_time) for c in tr.step(float(t), units)[0]]
    out += [(c.start_time, c.end_time) for c in tr.finish(40.0)]
    assert len(out) == 2 and out[0][1] == 19.0


@pytest.mark.parametrize('split', [False, True])
def test_unseen_hold_in_both_modes(splitter_mod, split):
    """Атлета 2 с не видно совсем (брызги) - одна попытка в обоих режимах."""
    zone = [[0, 50], [100, 50], [100, 100], [0, 100]]
    spans = [(2, 20, 100, 40, 170), (22, 35, 100, 40, 170)]
    got = _scan(splitter_mod, _scene(spans), split, size_filter=False, entry_zone=zone)
    assert len(got) == 1



def test_size_jump_inside_zone_is_same_athlete():
    """00022 ~182 с: в брызгах от катающегося (0.41) видна только верхняя
    часть (0.16), и она в зоне - тот же атлет; такой же скачок к мелкому
    вне зоны (ждущий в улове) - другой."""
    def mk(zone_small):
        tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                                   window_size=2, zone=True)
        for t in range(4):
            tr.step(float(t), [_zunit(t, 0.4, 0.6, True, hh=0.2)])
        rider = tr.tracks[0]
        tr.step(4.0, [_zunit(4, 0.45, 0.55, zone_small, hh=0.07)])
        return rider
    assert mk(True).last_box[3] - mk(True).last_box[1] < 0.2   # продолжил (×2.9)
    assert mk(False).last_box[3] - mk(False).last_box[1] > 0.3  # не продолжил


@pytest.mark.parametrize('split', [False, True])
def test_size_filter_keeps_fragment_next_to_open_attempt(splitter_mod, split):
    """Переворот: атлет 40 px (фильтр выучен), потом от него в брызгах
    только обрывок 8 px рядом - попытка продолжается на обрывке; такой же
    обрывок вдали без открытой попытки - отсекается."""
    spans = [(2, 30, 100, 40, 170), (30, 40, 110, 8, 165), (50, 62, 300, 8, 165)]
    got = _scan(splitter_mod, _scene(spans), split, size_filter=True)
    assert len(got) == 1 and got[0][1] >= 38


def test_min_duration_has_half_sample_slack(splitter_mod):
    """Шаг 0.96 с: попытка 1.92 с при минимуме 2 с - это «2 сэмпла», не
    выбрасывается; 0.96 с - выбрасывается."""
    import numpy as np
    from utils import DEFAULT_PROCESSING_PARAMS
    params = dict(DEFAULT_PROCESSING_PARAMS, min_attempt_duration=2.0)
    frame = np.zeros((10, 10, 3), np.uint8)
    got = []

    def fin(start, end, slack):
        r, _n = splitter_mod._finalize_attempt(
            1, start, end, 100.0, (0, 0, 5, 5), frame, frame, frame, frame,
            '/v/a.MTS', lambda a: got.append(a) or True, params, scan_mode=True,
            duration_slack=slack)
        return r is not None
    assert fin(10.0, 11.92, 0.48) and not fin(10.0, 11.92, 0.0)
    assert not fin(10.0, 10.96, 0.48)


def test_unmatched_fragment_does_not_start_new_track():
    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2)
    u = _unit(0, 0.5)
    u['fragment'] = True
    tr.step(0.0, [u])
    assert tr.tracks == []


def test_open_attempt_claims_athlete_in_zone_first():
    """00022 ~182 с: рядом с катающимся (попытка открыта) трек одинокой
    лодки без попытки; в брызгах от катающегося видна верхняя часть, чуть
    ближе к лодке - достаётся открытой попытке, а не лодке."""
    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2, zone=True)
    for t in range(5):
        tr.step(float(t), [_zunit(t, 0.27, 0.57, True, hh=0.2)])
    rider = tr.tracks[0]
    assert rider.in_attempt
    boat = _zunit(5, 0.42, 0.36, False, hh=0.05)
    boat['person_box'] = None
    tr.step(5.0, [_zunit(5, 0.27, 0.57, True, hh=0.2), boat])
    tr.step(6.0, [_zunit(6, 0.37, 0.48, True, hh=0.08)])
    assert rider.seen_now


def test_open_attempt_claims_boat_in_zone_first():
    """00022 ~35 с (№47/№48): после лупа в брызгах верх атлета другого цвета
    заводит свежий трек рядом; следующий сэмпл - одна лодка в зоне, чуть
    ближе к свежему треку - достаётся открытой попытке, а не ему."""
    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2, zone=True)
    for t in range(5):
        tr.step(float(t), [_zunit(t, 0.37, 0.6, True, hh=0.2)])
    rider = tr.tracks[0]
    assert rider.in_attempt
    tr.step(5.0, [])
    tr.tracks.append(M.Track(2))
    other = tr.tracks[-1]
    other.last_box = (0.41, 0.43, 0.47, 0.73)
    boat = _zunit(6, 0.42, 0.58, True, hh=0.3)
    boat['person_box'] = None
    tr.step(6.0, [boat])
    assert rider.seen_now and not other.seen_now


def test_loop_below_zone_does_not_split_attempt():
    """00011 ~614 с: на лупе лодку уносит ниже нарисованной зоны на 2
    сэмпла, атлет движется - попытка одна (как при «не видно»)."""
    def tl(t):
        if 5 <= t < 20 or 22 <= t < 30:
            return [(0.5, RIDER['y'], True)]
        if t == 20:
            return [(0.35, 0.69, False)]
        if t == 21:
            return [(0.45, 0.75, False)]
        return []
    assert run_zone(tl, 40) == [(5.0, 29.0)]


@pytest.mark.parametrize('split', [False, True])
def test_loop_below_zone_in_both_modes(splitter_mod, split):
    """Зона не доходит до низа кадра; на лупе лодку 2 сэмпла видно ниже
    зоны, атлет движется - попытка одна в обоих режимах."""
    zone = [[0, 50], [100, 50], [100, 80], [0, 80]]
    spans = [(2, 20, 100, 40, 150), (20, 21, 120, 40, 195), (21, 22, 140, 40, 195),
             (22, 35, 100, 40, 150)]
    got = _scan(splitter_mod, _scene(spans), split, size_filter=False, entry_zone=zone)
    assert len(got) == 1


def test_lost_attempt_does_not_steal_next_athlete_from_eddy():
    """2026-08-25, 00022 842-856 с (разметка #170): A катается, его смыло
    (не видно 3 сэмпла); ждавший в улове B заезжает в бочку - это попытка
    B, а не продолжение попытки A."""
    def tl(t):
        out = []
        if 5 <= t < 15:
            out.append((0.3, RIDER['y'], True))
        if 5 <= t < 18:
            out.append((0.6, 0.45, False, 0.13))   # ждёт у кромки бочки
        if 18 <= t < 35:
            out.append((0.6, RIDER['y'], True))
        return out
    att = run_zone(tl, 45)
    assert len(att) == 2
    (sa, ea), (sb, eb) = att
    assert ea == 14 and 17 <= sb <= 18 and eb == 34
