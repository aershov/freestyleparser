"""Подача ленты: «Остальные», ближайшая группа, цвета, метки разметок;
кроп атлета (выбор человека и прямоугольник)."""
import os

import numpy as np
import pytest

import athlete_crops as ac
import ribbon_model as rm


def _card(cid, members, level='none', athlete=None):
    return {'id': cid, 'members': list(members), 'representative': members[0],
            'level': level, 'athlete': athlete, 'name': athlete, 'number': None}


def _p(v, boat=3):
    v = np.asarray(v, dtype=float)
    b = np.zeros(18)
    b[boat] = 1.0
    return {'vest': v / np.linalg.norm(v), 'boat': b, 'version': 'track/v1'}


def test_collapse_rest_and_numbers():
    cards = [_card('g1', ['a', 'b', 'c']), _card('s1', ['d']),
             _card('s2', ['e'], level='hint', athlete='X'),
             _card('s3', ['f'], level='auto', athlete='Y'),      # уверенное имя - остаётся
             _card('g2', ['g', 'h'])]
    main, rest = rm.collapse_rest(cards)
    assert [c['id'] for c in main] == ['g1', 's3', 'g2']
    assert [c['id'] for c in rest] == ['s1', 's2']
    assert [c['number'] for c in main if c['level'] == 'none'] == [1, 2]
    assert rest[0]['number'] == 3
    assert rm.new_people_cards(cards) == [cards[0], cards[4]]


def test_nearest_groups_colors_member_index():
    P = {'a': _p([1, 0, 0]), 'b': _p([1, 0.1, 0]), 'c': _p([0.9, 0.3, 0]),
         'd': _p([0, 0, 1])}
    cards = [_card('A', ['a', 'b']), _card('C', ['c']), _card('D', ['d'])]
    rm.nearest_groups(cards, P)
    assert cards[0]['nearest'][0] == 'C' and cards[1]['nearest'][0] == 'A'
    assert 0 < cards[0]['nearest'][1] <= 1
    rm.assign_colors(cards)
    assert len({c['color'] for c in cards}) == 3
    idx = rm.member_index(cards)
    assert idx['b'] is cards[0] and idx['d'] is cards[2]
    one = [_card('A', ['a'])]
    assert rm.nearest_groups(one, P)[0]['nearest'] is None


def test_pick_box_prefers_roi_center_and_size():
    roi = [(25, 25), (75, 25), (75, 75), (25, 75)]
    boxes = [(0.0, 0.0, 0.1, 0.2, 0.9),          # вне ROI (берег)
             (0.30, 0.30, 0.36, 0.40, 0.9),      # мелкий у края ROI
             (0.45, 0.40, 0.55, 0.60, 0.8),      # в центре, крупнее
             (0.5, 0.5, 0.6, 0.6, 0.2)]          # неуверенный
    assert ac.pick_box(boxes, roi) == (0.45, 0.40, 0.55, 0.60)
    assert ac.pick_box([(0.0, 0.0, 0.1, 0.2, 0.9)], roi) is None


@pytest.mark.parametrize('box', [(0.45, 0.4, 0.55, 0.6), (0.0, 0.0, 0.05, 0.1),
                                 (0.9, 0.8, 1.0, 1.0), (0.1, 0.0, 0.9, 1.0)])
def test_crop_rect_inside_frame_with_aspect(box):
    W, H = 1920, 1080
    x1, y1, x2, y2 = ac.crop_rect(box, W, H)
    assert 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H
    assert (x2 - x1) / (y2 - y1) == pytest.approx(ac.CROP_ASPECT, rel=0.02)
    assert x2 - x1 >= W * ac.CROP_MIN_FRAC - 1
    # человек целиком в кропе, если помещается
    bx1, by1, bx2, by2 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    if bx2 - bx1 < x2 - x1 and by2 - by1 < y2 - y1:
        assert x1 <= bx1 + 1 and bx2 <= x2 + 1 and y1 <= by1 + 1 and by2 <= y2 + 1


def test_crop_unit_loop_not_waiting_person():
    """Луп: в центре ROI только лодка в воздухе (человек под водой), в
    улове у края ROI - ждущий атлет. Кроп - по лодке в центре."""
    roi = [(10, 10), (90, 10), (90, 90), (10, 90)]
    dets = [(0.40, 0.30, 0.60, 0.60, 0.40, 'boat'),
            (0.15, 0.15, 0.20, 0.25, 0.80, 'person'),
            (0.14, 0.22, 0.24, 0.26, 0.50, 'boat')]
    assert ac.pick_unit(dets, roi) == (0.40, 0.30, 0.60, 0.60)
    # человек в лодке в центре - рамка человек + лодка
    dets2 = [(0.45, 0.30, 0.55, 0.50, 0.9, 'person'),
             (0.38, 0.45, 0.62, 0.55, 0.7, 'boat')] + dets[1:]
    assert ac.pick_unit(dets2, roi) == (0.38, 0.30, 0.62, 0.55)
    # вне ROI - никого
    assert ac.pick_unit([(0.0, 0.0, 0.05, 0.05, 0.9, 'person')], roi) is None


def test_crop_by_track_box_without_model(tmp_path):
    import cv2
    import numpy as np
    img = np.zeros((360, 640, 3), np.uint8)
    src = tmp_path / 'cand_001.jpg'
    cv2.imwrite(str(src), img)
    out = ac.crop_path(str(tmp_path), str(src))
    assert '.athlete_crops' in out and os.path.basename(out) == 'cand_001.jpg'
    assert ac.make_crop(str(src), out, None, box=(0.4, 0.4, 0.5, 0.6))
    h, w = cv2.imread(out).shape[:2]
    assert abs(w / h - ac.CROP_ASPECT) < 0.05


def test_popup_stays_on_screen():
    from window_ui import popup_position
    scr = (0, 0, 1920, 1080)
    # карточка слева - превью справа от неё
    assert popup_position(100, 300, 240, 180, 500, 450, *scr, side='right') == (346, 260)
    # карточка у правого края - превью слева от неё
    assert popup_position(1600, 300, 240, 180, 500, 450, *scr, side='right') == (1094, 260)
    # у нижнего края - поднимается
    assert popup_position(100, 900, 240, 180, 500, 450, *scr, side='right')[1] == 630
    # подсказка под виджетом; у правого края - сдвиг влево, у нижнего - над ним
    assert popup_position(100, 300, 80, 20, 200, 60, *scr) == (112, 324)
    assert popup_position(1850, 300, 80, 20, 200, 60, *scr)[0] == 1720
    assert popup_position(100, 1050, 80, 20, 200, 60, *scr)[1] == 984


def test_affinity_order_and_confidence():
    rng = np.random.default_rng(5)
    base = rng.normal(size=64)
    other = rng.normal(size=64)
    boat = np.eye(18)[3]
    prof = {}
    for i in range(4):
        v = base + 0.05 * rng.normal(size=64)
        prof[f'a{i}'] = {'vest': v, 'boat': boat, 'version': 'track/v1'}
    prof['x'] = {'vest': other, 'boat': boat, 'version': 'track/v1'}
    card = _card('g', ['a0', 'a1', 'x', 'a2', 'a3'])
    rm.card_affinity([card], prof)
    assert rm.filter_order(card)[0] == 'x'           # чужая - первой
    assert card['confidence'] == 4 / 5
    single = _card('s', ['a0'])
    rm.card_affinity([single], prof)
    assert single['confidence'] is None and rm.filter_order(single) == ['a0']
