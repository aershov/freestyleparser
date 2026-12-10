"""Чистые функции: форматирование, разбор, геометрия ROI, атрибуция."""
import numpy as np
import pytest

import app as A
import day_files
import i18n
import processing_ui as P
import utils
from athlete_attribution import AthleteAttribution


@pytest.mark.parametrize('value, text', [
    (0.5, '1/2'), (1.0, '1'), (2.0, '2'), ('2', '2'),
    (2.5, '1'), (None, '1'), ('abc', '1'),  # неизвестное -> 1 с
])
def test_scan_step_to_str(value, text):
    assert P._scan_step_to_str(value) == text


@pytest.mark.parametrize('text, value', [
    ('1/2', 0.5), ('0.5', 0.5), (' 2 ', 2.0), ('1', 1.0), ('', 1.0), (None, 1.0),
])
def test_scan_step_from_str(text, value):
    assert P._scan_step_from_str(text) == value


def test_scan_step_roundtrip():
    for choice in P.SCAN_STEP_CHOICES:
        assert P._scan_step_to_str(P._scan_step_from_str(choice)) == choice


def test_natural_key_sorts_cameras():
    files = ['/v/CAM10.MTS', '/v/cam2.MTS', '/v/CAM1.MTS', '/v/00011.MTS']
    assert sorted(files, key=day_files.natural_key) == \
        ['/v/00011.MTS', '/v/CAM1.MTS', '/v/cam2.MTS', '/v/CAM10.MTS']


def test_live_num_str():
    assert A._live_num_str(5) == '0005'
    assert A._live_num_str(12345) == '12345'


SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]


@pytest.mark.parametrize('point, inside', [
    ((5, 5), True), ((15, 5), False), ((-1, 5), False), ((5, 11), False),
])
def test_point_in_polygon(point, inside):
    assert P.point_in_polygon(point, SQUARE) is inside


def test_create_polygon_mask():
    mask = P.create_polygon_mask(SQUARE, 20, 20)
    assert mask.shape == (20, 20) and mask.dtype == np.uint8
    assert mask[5, 5] == 255 and mask[15, 15] == 0


@pytest.mark.parametrize('roi, expected', [
    ((10, 20, 90, 80), (10, 20, 90, 80)),
    ((90, 80, 10, 20), (10, 20, 90, 80)),      # справа налево, снизу вверх
    ((90.0, 20, 10, 80.5), (10, 20, 90.0, 80.5)),
    ([10, 20, 90, 80], (10, 20, 90, 80)),      # list -> tuple
])
def test_normalize_rect(roi, expected):
    assert P.normalize_rect(roi) == expected


class _Canvas:
    def __init__(self):
        self.rects = []

    def delete(self, tag):
        self.rects = []

    def create_rectangle(self, *coords, **kw):
        self.rects.append(coords)


class _Event:
    def __init__(self, x, y):
        self.x, self.y = x, y


def _roi_editor():
    ed = P.ProcessingBlocksMixin()
    ed.canvas = _Canvas()
    ed._canvas_img_rect = (0, 0, 400, 200)
    ed.roi_mode = 'rectangle'
    ed.roi = None
    return ed


def test_roi_rectangle_drawn_right_to_left_is_normalized():
    ed = _roi_editor()
    ed.start_x, ed.start_y, ed.dragging = 300, 150, True
    ed.on_release(_Event(100, 50))
    assert ed.roi == (25.0, 25.0, 75.0, 75.0)


def test_roi_click_without_drag_keeps_previous():
    ed = _roi_editor()
    ed.roi = (25.0, 25.0, 75.0, 75.0)
    ed.start_x, ed.start_y, ed.dragging = 120, 80, True
    ed.on_release(_Event(120, 80))
    assert ed.roi == (25.0, 25.0, 75.0, 75.0)
    assert ed.canvas.rects == [(100.0, 50.0, 300.0, 150.0)]
    assert ed.dragging is False


def test_is_flat_rectangle():
    assert A.FreestyleParserApp._is_flat_rectangle((1, 2, 3, 4.5))
    # полигон из 4 точек тоже имеет len == 4
    assert not A.FreestyleParserApp._is_flat_rectangle([[0, 0], [1, 0], [1, 1], [0, 1]])


def test_fmt_size():
    f = A.FreestyleParserApp._fmt_size
    assert f(512 * 1024) == '512 КБ'
    assert f(5 * 1024 ** 2) == '5 МБ'
    assert f(int(1.5 * 1024 ** 3)) == '1.5 ГБ'


def test_fmt_eta():
    f = A.FreestyleParserApp._fmt_eta
    assert f(42) == '~42 с'
    assert f(125) == '~2 мин 5 с'
    assert f(-3) == '~0 с'


def test_short():
    f = A.FreestyleParserApp._short
    assert f('Анна', 16) == 'Анна'
    assert f('x' * 20, 5) == 'xxxx…'


@pytest.mark.parametrize('value, rate', [
    ('96/1', 96.0), ('30000/1001', 30000 / 1001), ('24.0', 24.0),
    ('0/0', 0.0), ('garbage', 0.0), (None, 0.0),
])
def test_parse_rate(value, rate):
    assert utils._parse_rate(value) == pytest.approx(rate)


def test_get_next_attempt_number(tmp_path):
    assert utils.get_next_attempt_number(str(tmp_path / 'нет')) == 1
    for name in ('0001.mp4', '0007.mp4', '0003.jpg', 'note.mp4', '12.mp4'):
        (tmp_path / name).write_bytes(b'')
    assert utils.get_next_attempt_number(str(tmp_path)) == 8


def test_tr_formats_and_translates():
    assert i18n.tr('{n:.1f} ГБ', n=1.25) == '1.2 ГБ'
    i18n.set_language('en', notify=False)
    try:
        assert i18n.tr('{n:.1f} ГБ', n=1.25) == '1.2 GB'
        # отсутствующий ключ - русский исходник, без падения
        assert i18n.tr('Нет такого ключа {x}', x=1) == 'Нет такого ключа 1'
    finally:
        i18n.set_language('ru', notify=False)


@pytest.mark.parametrize('broken, fixed', [
    ('Петр'.encode('utf-8').decode('cp1251'), 'Петр'),
    ('Anna', 'Anna'),
    ('Анна', 'Анна'),  # уже нормальная кириллица - как есть
])
def test_repair_mojibake(broken, fixed):
    assert AthleteAttribution.repair_mojibake(broken) == fixed


def test_attempt_athlete_sim_prefers_matching_sample():
    attr = AthleteAttribution(app=None)
    vest = np.zeros(8)
    vest[0] = 1.0
    boat = np.zeros(18)
    boat[3] = 1.0
    profile = {'vest': vest, 'boat': boat}
    other = np.zeros(8)
    other[1] = 1.0
    bank_same = {'vest': [other, vest], 'boat': [boat, boat]}  # max по сэмплам
    bank_other = {'vest': [other], 'boat': [np.roll(boat, 9)]}
    s_same = attr.attempt_athlete_sim(profile, bank_same)[0]
    s_other = attr.attempt_athlete_sim(profile, bank_other)[0]
    assert s_same == pytest.approx(1.0)
    assert s_other < s_same


def test_tr_placeholder_named_key():
    """Плейсхолдер {key} не конфликтует с аргументом tr (раньше TypeError:
    ввод нечислового параметра в UI ронял «Обработать»)."""
    assert i18n.tr('Параметр {key}: {value}', key='scan', value='x') == \
        'Параметр scan: x'
