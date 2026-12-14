"""Атлеты на плитках (tiles_model): ярлыки, фильтры, подсказки,
объединение/забыть в библиотеке, перенос дня."""
import numpy as np
import pytest

import athlete_groups as ag
import day_athletes as da
import tiles_model as tm
from athlete_library import AthleteLibrary, HSV_DIM, VEST_DIM

DIM = VEST_DIM


def _base(seed):
    v = np.random.default_rng(seed).normal(size=DIM)
    return v / np.linalg.norm(v)


def _prof(base, k, boat_bin, version='track/v1'):
    v = base + 0.25 * np.random.default_rng(1000 + k).normal(size=DIM) / np.sqrt(DIM)
    b = np.zeros(18)
    b[boat_bin] = 1.0
    return {'vest': v / np.linalg.norm(v), 'boat': b, 'version': version}


def _day():
    data = {'attempts': {}}
    da.set_attempt(data, '0001.mp4', 'a', tm.CONFIRMED)
    da.set_attempt(data, '0002.mp4', 'a', tm.SUGGESTED, 0.9, level='auto')
    da.set_attempt(data, '0003.mp4', 'b', tm.SUGGESTED, 0.86, level='hint')
    da.set_attempt(data, '0004.mp4', 'old', tm.CONFIRMED)    # атлет влит в b
    da.set_attempt(data, '0005.mp4', 'gone', tm.CONFIRMED)   # забыт
    return data


NAMES = ['0001.mp4', '0002.mp4', '0003.mp4', '0004.mp4', '0005.mp4', '0006.mp4']


def _canon(aid):
    return {'a': 'a', 'b': 'b', 'old': 'b'}.get(aid)


def test_tile_labels():
    d = _day()['attempts']
    assert tm.tile_label(d, '0001.mp4', _canon) == (tm.LABEL_CONFIRMED, 'a')
    assert tm.tile_label(d, '0002.mp4', _canon) == (tm.LABEL_AUTO, 'a')
    assert tm.tile_label(d, '0003.mp4', _canon) == (tm.LABEL_HINT, 'b')
    assert tm.tile_label(d, '0004.mp4', _canon) == (tm.LABEL_CONFIRMED, 'b')
    assert tm.tile_label(d, '0005.mp4', _canon) == (tm.LABEL_NONE, None)
    assert tm.tile_label(d, '0006.mp4', _canon) == (tm.LABEL_NONE, None)
    # старые suggested без level (перенос assignments.yaml) - как auto
    d2 = {'x': {'athlete': 'a', 'status': tm.SUGGESTED, 'sim': 0.9}}
    assert tm.tile_label(d2, 'x') == (tm.LABEL_AUTO, 'a')


def test_filters_and_counts():
    d = _day()['attempts']
    c = tm.filter_counts(NAMES, d, _canon)
    assert c == {'all': 6, 'none': 2, 'review': 2, 'athletes': {'a': 2, 'b': 2}}
    f = lambda flt: tm.filter_attempts(NAMES, d, flt, _canon)  # noqa: E731
    assert f((tm.F_ALL,)) == NAMES
    assert f((tm.F_NONE,)) == ['0005.mp4', '0006.mp4']
    assert f((tm.F_REVIEW,)) == ['0002.mp4', '0003.mp4']
    assert f((tm.F_ATHLETE, 'b')) == ['0003.mp4', '0004.mp4']
    assert f(()) == NAMES


def test_canonicalize_and_drop():
    data = _day()
    assert tm.canonicalize_day(data, _canon)
    assert data['attempts']['0004.mp4']['athlete'] == 'b'
    assert '0005.mp4' not in data['attempts']
    assert not tm.canonicalize_day(data, _canon)
    assert tm.drop_athlete(data, 'b') == 2
    assert sorted(data['attempts']) == ['0001.mp4', '0002.mp4']


def _banks(bases, boats, names):
    out = {}
    for n in names:
        b = np.zeros(18)
        b[boats[n]] = 1.0
        out[n] = {'name': n, 'vest': [bases[n]], 'boat': [b]}
    return out


def test_apply_suggestions_levels():
    bases = {'A': _base(1), 'B': _base(2), 'C': _base(3)}
    boats = {'A': 2, 'B': 9, 'C': 15}
    profiles = {'0001.mp4': _prof(bases['A'], 1, 2), '0002.mp4': _prof(bases['A'], 2, 2),
                '0003.mp4': _prof(bases['C'], 3, 15), '0004.mp4': _prof(bases['B'], 4, 9)}
    banks = _banks(bases, boats, ['A', 'B'])
    banks['bank:x'] = {'name': 'Чужой', 'vest': [bases['C']], 'boat': [np.eye(18)[15]]}
    data = {'attempts': {}}
    da.set_attempt(data, '0004.mp4', 'B', tm.CONFIRMED)
    da.set_attempt(data, '0003.mp4', 'A', tm.SUGGESTED, 0.9, level='auto')   # устарела
    counts = tm.apply_suggestions(data, profiles, banks, sorted(profiles) + ['0009.mp4'],
                                  roster={'A', 'B'})
    a = data['attempts']
    assert a['0004.mp4']['status'] == tm.CONFIRMED                 # не тронута
    assert '0003.mp4' not in a                                     # C только в банке
    assert a['0001.mp4'] == {'athlete': 'A', 'status': tm.SUGGESTED,
                             'sim': a['0001.mp4']['sim'], 'level': ag.LEVEL_AUTO}
    assert counts == {'confirmed': 1, 'none': 1, 'auto': 2, 'hint': 0}
    # «двойник» A2 рядом с A: уровень по отрыву (hint) или снята
    for f in (0.12, 0.15, 0.2, 0.3):
        twin = bases['A'] + f * bases['B']
        banks['A2'] = {'name': 'A2', 'vest': [twin / np.linalg.norm(twin)],
                       'boat': [banks['A']['boat'][0]]}
        s = ag.suggest_names([{'members': ['x']}], {'x': profiles['0001.mp4']}, banks)[0]
        tm.apply_suggestions(data, profiles, banks, ['0001.mp4'], roster={'A', 'A2', 'B'})
        if s['level'] == ag.LEVEL_HINT:
            assert a['0001.mp4']['level'] == 'hint'
            break
    else:
        pytest.fail('не нашлось случая hint')


def test_attempt_candidates_and_needs_profile():
    bases = {'A': _base(1), 'B': _base(2)}
    banks = _banks(bases, {'A': 2, 'B': 9}, ['A', 'B'])
    p = _prof(bases['A'], 1, 2)
    c = tm.attempt_candidates(p, banks)
    assert c[0][0] == 'A' and c[0][1] > c[1][1]
    assert tm.attempt_candidates(None, banks) == []
    profiles = {'1.mp4': p, '2.mp4': dict(p, version=None)}
    assert tm.needs_profile(profiles, ['1.mp4', '2.mp4', '3.mp4'], 'track/v1') == ['2.mp4', '3.mp4']


def _vec(seed):
    v = np.zeros(VEST_DIM)
    v[HSV_DIM:] = np.random.default_rng(seed).normal(size=VEST_DIM - HSV_DIM)
    return v


def test_seed_samples_idempotent(tmp_path):
    lib = AthleteLibrary(str(tmp_path))
    aid = lib.create('Анна')
    data = {'attempts': {}}
    da.set_attempt(data, '0001.mp4', aid, tm.CONFIRMED)
    da.set_attempt(data, '0002.mp4', aid, tm.SUGGESTED, level='auto')
    profiles = {'0001.mp4': {'vest': _vec(1), 'boat': np.zeros(18), 'version': 'track/v1'},
                '0002.mp4': {'vest': _vec(2), 'boat': np.zeros(18), 'version': 'track/v1'}}
    assert tm.seed_samples(lib, data, 'day', profiles, sorted(profiles), 'track/v1') == 1
    assert tm.seed_samples(lib, data, 'day', profiles, sorted(profiles), 'track/v1') == 1
    assert lib.sample_count(aid) == 1


def test_library_merge_and_canonical(tmp_path):
    lib = AthleteLibrary(str(tmp_path))
    a, b, c = lib.create('Анна'), lib.create('Аня'), lib.create('Вера')
    lib.add_sample(a, _vec(1), None, source='d/1')
    lib.add_sample(b, _vec(2), None, source='d/2')
    lib.link(b, 'bank1', 'x')
    lib.set_me(b)
    lib.merge(a, b)
    assert b not in lib.athletes() and lib.sample_count(a) == 2
    assert lib.athletes()[a]['same_as'] == [{'bank': 'bank1', 'id': 'x'}]
    assert lib.me() == a
    assert lib.canonical(b) == a and lib.canonical(a) == a
    # цепочка объединений
    lib.merge(c, a)
    lib2 = AthleteLibrary(str(tmp_path))          # перечитать с диска
    assert lib2.canonical(b) == c and lib2.canonical(a) == c
    assert lib2.sample_count(c) == 2
    lib2.forget(c)
    assert lib2.canonical(b) is None and lib2.canonical('nope') is None
    lib2.merge(lib2.create('X'), lib2.find_by_name('X'))  # сам с собой - ничего


def test_migrate_on_open(tmp_path):
    """Перенос дня, как делает _athletes_migrate_day при открытии."""
    import yaml
    day = tmp_path / 'day'
    day.mkdir()
    (day / 'mapping.yaml').write_text(yaml.safe_dump(
        {'Анна': ['0001.mp4', '0002.mp4'], 'Борис': ['0003.mp4']}, allow_unicode=True),
        encoding='utf-8')
    (day / 'assignments.yaml').write_text(yaml.safe_dump(
        {'0004.mp4': {'athlete': 'Борис', 'sim': 0.91}}, allow_unicode=True), encoding='utf-8')
    lib = AthleteLibrary(str(tmp_path / 'app'))
    assert da.migrate_day(str(day), lib) == 4
    data = da.load_day(str(day))
    anna = lib.find_by_name('Анна')
    c = tm.filter_counts(['0001.mp4', '0002.mp4', '0003.mp4', '0004.mp4', '0005.mp4'],
                         data['attempts'], lib.canonical)
    assert c['athletes'][anna] == 2 and c['review'] == 1 and c['none'] == 1
    assert tm.tile_label(data['attempts'], '0004.mp4', lib.canonical)[0] == tm.LABEL_AUTO
    assert da.migrate_day(str(day), lib) == 0                   # однократно


@pytest.mark.parametrize('flt', [(tm.F_ALL,), (tm.F_NONE,), (tm.F_REVIEW,)])
def test_filter_empty_day(flt):
    assert tm.filter_attempts([], {}, flt) == []


def test_library_rows_and_merge_order(tmp_path):
    lib = AthleteLibrary(str(tmp_path))
    b, a = lib.create('Борис'), lib.create('анна')
    lib.add_sample(b, _vec(1), None)
    lib.set_me(a)
    rows = tm.library_rows(lib)
    assert [r[1] for r in rows] == ['анна', 'Борис']
    assert rows[0][2] is True and rows[1][3] == 1
    by = {r[0]: r for r in rows}
    assert tm.merge_order(by, a, b) == (b, a)      # у Бориса больше образцов
    lib.add_sample(a, _vec(2), None)
    by = {r[0]: r for r in tm.library_rows(lib)}
    assert tm.merge_order(by, b, a) == (a, b)      # поровну - «это я»


def test_prune_day_athletes(tmp_path):
    """Подписи на удалённые клипы убираются; ключи разметок не трогаются."""
    import athletes_tiles

    class Host(athletes_tiles.AthletesTilesMixin):
        output_folder = str(tmp_path)

        def _ribbon_lock_obj(self):
            import threading
            return threading.Lock()

    (tmp_path / '0001.mp4').write_bytes(b'')
    data = {'attempts': {}}
    da.set_attempt(data, '0001.mp4', 'a', tm.CONFIRMED)
    da.set_attempt(data, '0002.mp4', 'a', tm.CONFIRMED)
    da.set_attempt(data, 'CAM.MTS@12.00', 'a', tm.CONFIRMED)
    da.save_day(str(tmp_path), data)
    h = Host()
    assert h._prune_day_athletes() == 1
    assert set(da.load_day(str(tmp_path))['attempts']) == {'0001.mp4', 'CAM.MTS@12.00'}
    assert h._prune_day_athletes(['0001.mp4']) == 1
    assert set(da.load_day(str(tmp_path))['attempts']) == {'CAM.MTS@12.00'}


def test_roster_rules():
    """Автоярлык - только атлету состава; вне состава и без состава -
    подсказка на проверку."""
    bases = {'A': _base(1), 'B': _base(2)}
    banks = _banks(bases, {'A': 2, 'B': 9}, ['A', 'B'])
    profiles = {'0001.mp4': _prof(bases['A'], 1, 2), '0002.mp4': _prof(bases['B'], 2, 9)}
    names = sorted(profiles)

    # состава нет (в дне ничего не подтверждено) - всё на проверку
    data = {'attempts': {}}
    counts = tm.apply_suggestions(data, profiles, banks, names)
    assert counts['auto'] == 0 and counts['hint'] == 2
    assert data['attempts']['0001.mp4']['athlete'] == 'A'
    assert tm.tile_label(data['attempts'], '0001.mp4')[0] == tm.LABEL_HINT

    # состав по подтверждённой попытке A: A - авто, B (вне состава) - подсказка
    data = {'attempts': {}}
    da.set_attempt(data, '0009.mp4', 'A', tm.CONFIRMED)
    assert tm.day_roster(data) == {'A'}
    counts = tm.apply_suggestions(data, profiles, banks, names)
    assert data['attempts']['0001.mp4']['level'] == 'auto'
    assert data['attempts']['0002.mp4'] == {'athlete': 'B', 'status': tm.SUGGESTED,
                                            'sim': data['attempts']['0002.mp4']['sim'],
                                            'level': 'hint'}
    assert counts['auto'] == 1 and counts['hint'] == 1

    # отмеченная карточка ленты добавляет в состав
    assert tm.day_roster(data, extra={'B'}) == {'A', 'B'}
    tm.apply_suggestions(data, profiles, banks, names, roster={'A', 'B'})
    assert data['attempts']['0002.mp4']['level'] == 'auto'


def test_old_profiles_not_compared():
    """Профиль старой версии (без version) с банками не сравнивается:
    ни подсказок, ни кандидатов в меню; в ленту/библиотеку не идёт."""
    import ribbon_model as rm
    bases = {'A': _base(1)}
    banks = _banks(bases, {'A': 2}, ['A'])
    old = dict(_prof(bases['A'], 1, 2), version=None)
    assert tm.attempt_candidates(old, banks) == []
    data = {'attempts': {}}
    counts = tm.apply_suggestions(data, {'0001.mp4': old}, banks, ['0001.mp4'], roster={'A'})
    assert data['attempts'] == {} and counts['auto'] == counts['hint'] == 0
    assert rm.build_cards(['c@1.00'], {'c@1.00': old}, {}, banks) == []
    assert ag.comparable({'x': old, 'y': _prof(bases['A'], 2, 2)}).keys() == {'y'}


def test_profile_version_matches_track_profile():
    import track_profile
    assert ag.PROFILE_VERSION == track_profile.PROFILE_VERSION
