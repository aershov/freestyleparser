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
        return [type('R', (), {'boxes': [_Box(b[0], b[2] if len(b) > 2 else 0, b[1])
                                         for b in boxes]})()]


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


# --- фильтр слишком мелких/крупных (size_filter), оба режима ---

def test_size_model_learns_then_filters():
    sm = M.SizeModel()
    assert sm.accepts(0.01) and sm.accepts(0.99)  # ещё учится
    for _ in range(M.SIZE_MIN_OBS):
        sm.add(0.25)
    assert sm.typical() == pytest.approx(0.25)
    assert sm.accepts(0.2) and sm.accepts(0.45)
    assert not sm.accepts(0.1)   # далеко за спотом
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


def _scan(splitter_mod, schedule, split, size_filter):
    from utils import DEFAULT_PROCESSING_PARAMS
    got = []
    cls = splitter_mod._MultiDetector if split else splitter_mod._Detector
    det = cls(_FakeYolo(schedule), None, '/v/a.MTS', analysis_rate=1.0,
              real_duration=70.0, params=dict(DEFAULT_PROCESSING_PARAMS),
              min_strength=0.3, attempt_number=1,
              callback=lambda a: got.append((a.start, a.end)) or True, scan_mode=True,
              size_model=M.SizeModel() if size_filter else None,
              band_model=M.BandModel() if size_filter else None)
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


# --- полоса попыток по высоте (ждущие в улове выше полосы) ---

def test_band_model_learns_then_marks_eddy():
    bm = M.BandModel()
    assert not bm.above(0.1)  # ещё учится
    for i in range(M.BAND_MIN_OBS):
        bm.add(0.5 + 0.01 * (i % 5))
    assert bm.above(0.3)       # улово у задней кромки
    assert not bm.above(0.5)


def test_tracker_eddy_does_not_start_after_band_learned():
    """Между заездами в бочке никого, в улове подгребает каякер того же
    размера: попытку он не открывает, заехав в бочку - открывает."""
    def tl(t):
        if 5 <= t < 25:
            return [(0.5, BLUE, 0.15, RIDER['hh'])]
        if 30 <= t < 50:
            return [(0.5, RED, RIDER['y'], RIDER['hh'])]
        return []
    bm = M.BandModel()
    for _ in range(M.BAND_MIN_OBS):
        bm.add(RIDER['y'])
    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2, band_model=bm)
    out = []
    for t in range(60):
        units = [_unit(t, a[0], color=a[1], y=a[2], hh=a[3]) for a in tl(t)]
        out += tr.step(float(t), units)[0]
    out += tr.finish(60.0)
    assert [o.start_time >= 30 for o in out] == [True]


@pytest.mark.parametrize('split', [False, True])
def test_eddy_band_blocks_start_in_both_modes(splitter_mod, split):
    """Катающийся внизу кадра 2..30 (полоса выучена), потом каякер того же
    размера у верхней кромки 36..50 - попытки нет; без фильтра - есть."""
    spans = [(2, 30, 100, 40, 170), (36, 50, 250, 40, 60)]
    assert len(_scan(splitter_mod, _scene(spans), split, size_filter=True)) == 1
    assert len(_scan(splitter_mod, _scene(spans), split, size_filter=False)) == 2


def test_eddy_athlete_does_not_continue_washed_out_attempt():
    """00011 ~124 с: A смыло, через сэмпл ждущий в улове B (в стороне и
    выше полосы) - не продолжение A; A закрывается, B открывает свою
    попытку, только заехав в бочку."""
    def tl(t):
        if 5 <= t < 24:
            return [(0.3, None, RIDER['y'], RIDER['hh'])]
        if 25 <= t < 29:
            return [(0.6, None, 0.15, RIDER['hh'])]
        if 29 <= t < 50:
            return [(0.5, None, RIDER['y'], RIDER['hh'])]
        return []
    bm = M.BandModel()
    for _ in range(M.BAND_MIN_OBS):
        bm.add(RIDER['y'])
    tr = M.MultiAthleteTracker(rate=1.0, min_pause=2.0, min_strength=0.3,
                               window_size=2, band_model=bm)
    out = []
    for t in range(60):
        units = [_unit(t, a[0], color=a[1], y=a[2], hh=a[3]) for a in tl(t)]
        out += tr.step(float(t), units)[0]
    out += tr.finish(60.0)
    att = sorted((o.start_time, o.end_time) for o in out)
    assert len(att) == 2
    (sa, ea), (sb, eb) = att
    assert ea <= 27 and 29 <= sb <= 31 and eb >= 50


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
    allowed, _units = det._spot_filter(res, 400, 200)
    assert id(person) in allowed and id(paddle) in allowed
    assert id(far) not in allowed


def test_learned_seed_and_export():
    sm, bm = M.SizeModel(), M.BandModel()
    assert M.export_learned(sm, bm) == {}
    sm.seed(0.22)
    bm.seed(0.33)
    assert sm.typical() == pytest.approx(0.22)   # действует сразу
    assert bm.top() == pytest.approx(0.33)
    assert bm.above(0.25) and not bm.above(0.4)
    assert M.export_learned(sm, bm) == {'size': 0.22, 'band_top': 0.33}


def test_process_video_seeds_and_reports_learned(splitter_mod, monkeypatch):
    """process_video: learned - стартовое значение моделей, learned_out -
    выученное (без файлов: пустой прогон отдаёт стартовые значения)."""
    seen = {}

    class Det:
        attempt_number = 1

        def __init__(self, *a, size_model=None, band_model=None, **k):
            seen['size'] = size_model.typical()
            seen['band'] = band_model.top()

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
                               learned={'size': 0.2, 'band_top': 0.3}, learned_out=out)
    assert seen == {'size': pytest.approx(0.2), 'band': pytest.approx(0.3)}
    assert out == {'size': 0.2, 'band_top': 0.3}


def test_learned_saved_with_roi_and_reset_on_roi_change(tmp_path):
    """processing.yaml дня: learned сохраняется секцией рядом с roi (прочие
    поля не трогаются) и не используется, если ROI изменился."""
    import yaml
    from types import SimpleNamespace

    from processing_ui import ProcessingBlocksMixin as P
    cfg = tmp_path / 'processing.yaml'
    cfg.write_text(yaml.dump({'processing-config': {'roi_mode': 'polygon', 'x': 1}}))
    app = SimpleNamespace(roi=[(1.0, 2.0), (3.0, 4.0), (5.0, 1.0)], roi_mode='polygon',
                          processing_config_file=str(cfg), log=lambda *a: None)
    for name in ('_roi_key', '_learned_seed', '_store_learned'):
        setattr(app, name, getattr(P, name).__get__(app))
    assert app._learned_seed() is None
    app._store_learned({'size': 0.2, 'band_top': 0.3})
    saved = yaml.safe_load(cfg.read_text())['processing-config']
    assert saved['x'] == 1 and saved['learned']['size'] == 0.2
    assert app._learned_seed()['band_top'] == 0.3
    app.roi = [(1.0, 2.0), (3.0, 4.0), (6.0, 1.0)]   # ROI поправили
    assert app._learned_seed() is None
