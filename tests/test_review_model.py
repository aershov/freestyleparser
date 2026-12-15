"""«На проверку» по группам (review_model) и «Отделить» в правиле подсказок."""
import numpy as np

import day_athletes as da
import review_model as rv
import ribbon_model as rm
import tiles_model as tm
from athlete_library import VEST_DIM


def _card(cid, members, level, athlete=None, outliers=None):
    return {'id': cid, 'members': members, 'level': level, 'athlete': athlete,
            'outliers': outliers or {}}


def _day():
    d = {'attempts': {}}
    for n in ('1.mp4', '2.mp4', '3.mp4'):
        da.set_attempt(d, n, 'anna', tm.SUGGESTED, 0.9, level='auto')
    da.set_attempt(d, '4.mp4', 'boris', tm.SUGGESTED, 0.86, level='hint')
    da.set_attempt(d, '5.mp4', 'anna', tm.CONFIRMED)
    da.set_attempt(d, '6.mp4', 'anna', tm.CONFIRMED)
    da.set_attempt(d, '7.mp4', 'anna', tm.CONFIRMED)
    da.set_attempt(d, '8.mp4', 'old', tm.SUGGESTED, 0.87, level='hint')  # без профиля
    return d


def test_queue_groups_by_card_and_hint():
    d = _day()
    cards = [_card('group:1', ['1.mp4', '2.mp4', '3.mp4', '4.mp4', '9.mp4'], 'hint', 'anna'),
             _card('athlete:anna', ['5.mp4', '6.mp4', '7.mp4'], rm.CONFIRMED, 'anna',
                   outliers={'7.mp4': (0.5, None, None)})]
    canon = {'anna': 'anna', 'boris': 'boris', 'old': 'boris'}.get
    q = rv.review_queue(cards, d['attempts'], clips=[f'{i}.mp4' for i in range(1, 10)],
                        canonical=canon)
    assert [(g['kind'], g['athlete'], g['members']) for g in q] == [
        (rv.KIND_SUGGESTED, 'anna', ['1.mp4', '2.mp4', '3.mp4']),
        (rv.KIND_SUGGESTED, 'boris', ['4.mp4']),       # та же группа дня, другая подсказка
        (rv.KIND_SUGGESTED, 'boris', ['8.mp4']),       # вне карточек, объединённый атлет
        (rv.KIND_OUTLIERS, 'anna', ['7.mp4'])]         # выбросы - в конце
    assert q[0]['level'] == 'auto' and q[1]['level'] == 'hint'
    assert q[0]['score'] == 0.9
    assert rv.queue_size(q) == (4, 6)
    # признанный выброс больше не в очереди
    q2 = rv.review_queue(cards, d['attempts'], outliers_ok=['7.mp4'])
    assert [g['kind'] for g in q2] == [rv.KIND_SUGGESTED, rv.KIND_SUGGESTED]


def test_current_index():
    q = [{'id': 'a'}, {'id': 'b'}, {'id': 'c'}]
    assert rv.current_index(q, 'b', 0) == 1
    assert rv.current_index(q, 'gone', 1) == 1          # группа ушла - следующая на её месте
    assert rv.current_index(q, 'gone', 7) == 2          # была последней
    assert rv.current_index(q, None, -3) == 0
    assert rv.current_index([], 'a', 0) is None


def test_outliers_ok_and_separate():
    d = _day()
    rv.mark_outliers_ok(d, ['7.mp4', '7.mp4'])
    assert d[rv.OUTLIERS_OK] == ['7.mp4']
    cards = [_card('x', ['5.mp4', '7.mp4'], rm.CONFIRMED, 'anna',
                   outliers={'7.mp4': (0.5, None, None), '5.mp4': (0.5, None, None)})]
    rv.drop_ok_outliers(cards, d[rv.OUTLIERS_OK])
    assert list(cards[0]['outliers']) == ['5.mp4']

    rv.separate(d, ['1.mp4', '5.mp4'])
    assert '1.mp4' not in d['attempts']                 # подсказка снята
    assert d['attempts']['5.mp4']['status'] == tm.CONFIRMED   # подтверждённую снимает reset
    assert d[rv.SEPARATE] == ['1.mp4', '5.mp4']
    rv.unseparate(d, ['1.mp4', '5.mp4'])
    assert rv.SEPARATE not in d


def test_transfer_cut_keeps_separate():
    d = {'attempts': {}, 'separate': ['a.MTS@1.00']}
    assert rm.transfer_cut(d, 'a.MTS@1.00', '0001.mp4')
    assert d['separate'] == ['0001.mp4']


def _base(seed):
    v = np.random.default_rng(seed).normal(size=VEST_DIM)
    return v / np.linalg.norm(v)


def _prof(base, k, boat_bin):
    v = base + 0.25 * np.random.default_rng(1000 + k).normal(size=VEST_DIM) / np.sqrt(VEST_DIM)
    b = np.zeros(18)
    b[boat_bin] = 1.0
    return {'vest': v / np.linalg.norm(v), 'boat': b, 'version': 'track/v1'}


def test_apply_suggestions_skips_separated():
    base = _base(1)
    banks = {'A': {'name': 'A', 'vest': [base], 'boat': [np.eye(18)[2]]}}
    profiles = {f'{i}.mp4': _prof(base, i, 2) for i in range(1, 5)}
    names = sorted(profiles)
    data = {'attempts': {}}
    da.set_attempt(data, '1.mp4', 'A', tm.CONFIRMED)
    tm.apply_suggestions(data, profiles, banks, names)
    assert data['attempts']['4.mp4']['level'] == 'auto'
    rv.separate(data, ['4.mp4'])
    da.set_attempt(data, '4.mp4', 'A', tm.SUGGESTED, 0.9, level='auto')  # старая подпись
    counts = tm.apply_suggestions(data, profiles, banks, names)
    assert '4.mp4' not in data['attempts']
    assert data['attempts']['3.mp4']['athlete'] == 'A'
    assert counts['none'] == 1
    # clip_cards: отделённый клип - своя карточка
    cards = rm.clip_cards(names, profiles, data['attempts'], banks, separate=['4.mp4'])
    assert any(c['members'] == ['4.mp4'] for c in cards)


def test_card_queue_for_scan_marks():
    cards = [_card('group:a', ['s@1.00', 's@2.00'], 'hint', 'anna'),
             _card('group:b', ['s@3.00', 's@4.00', 's@5.00'], 'auto', 'boris'),
             _card('group:c', ['s@6.00'], 'none'),
             _card('athlete:anna', ['s@7.00', 's@8.00', 's@9.00'], rm.CONFIRMED, 'anna',
                   outliers={'s@9.00': (0.4, None, None)})]
    q = rv.card_queue(cards)
    assert [(g['members'], g['level'], g['src']) for g in q] == [
        (['s@3.00', 's@4.00', 's@5.00'], 'auto', 'cands'),
        (['s@1.00', 's@2.00'], 'hint', 'cands'),
        (['s@9.00'], rm.CONFIRMED, 'cands')]
    assert rv.card_queue(cards, outliers_ok=['s@9.00'])[-1]['kind'] == rv.KIND_SUGGESTED
    # общая очередь: выбросы клипов и разметок - после всех подсказок
    clips_q = [{'id': 'x', 'kind': rv.KIND_OUTLIERS, 'members': ['1.mp4']},
               {'id': 'y', 'kind': rv.KIND_SUGGESTED, 'members': ['2.mp4']}]
    merged = rv.merge_queues(clips_q, q)
    assert [g['kind'] for g in merged] == [rv.KIND_SUGGESTED] * 3 + [rv.KIND_OUTLIERS] * 2


def test_transfer_cut_keeps_outliers_ok():
    d = {'attempts': {'a@1.00': {'athlete': 'x', 'status': 'confirmed'}},
         'outliers_ok': ['a@1.00']}
    assert rm.transfer_cut(d, 'a@1.00', '0001.mp4')
    assert d['outliers_ok'] == ['0001.mp4'] and '0001.mp4' in d['attempts']
