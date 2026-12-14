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


def test_apply_suggestions_groups():
    """Авто - только в группе, привязанной подтверждённой попыткой; группа
    без подтверждённых - подсказка «Имя?»; незнакомые - без подсказки и
    считаются новыми группами."""
    bases = {'A': _base(1), 'B': _base(2), 'C': _base(3)}
    banks = _banks(bases, {'A': 2, 'B': 9}, ['A', 'B'])
    banks['bank:x'] = {'name': 'Чужой', 'vest': [bases['C']], 'boat': [np.eye(18)[15]]}
    profiles = {'0001.mp4': _prof(bases['A'], 1, 2), '0002.mp4': _prof(bases['A'], 2, 2),
                '0003.mp4': _prof(bases['A'], 3, 2),
                '0004.mp4': _prof(bases['B'], 4, 9), '0005.mp4': _prof(bases['B'], 5, 9),
                '0006.mp4': _prof(bases['C'], 6, 15), '0007.mp4': _prof(bases['C'], 7, 15)}
    names = sorted(profiles) + ['0009.mp4']
    data = {'attempts': {}}
    da.set_attempt(data, '0001.mp4', 'A', tm.CONFIRMED)
    da.set_attempt(data, '0006.mp4', 'A', tm.SUGGESTED, 0.9, level='auto')   # устарела
    counts = tm.apply_suggestions(data, profiles, banks, names)
    a = data['attempts']
    assert a['0001.mp4']['status'] == tm.CONFIRMED                 # не тронута
    for n in ('0002.mp4', '0003.mp4'):                             # группа A привязана
        assert a[n]['athlete'] == 'A' and a[n]['level'] == 'auto'
    for n in ('0004.mp4', '0005.mp4'):                             # B без подтверждённых
        assert a[n]['athlete'] == 'B' and a[n]['level'] == 'hint'
    assert '0006.mp4' not in a and '0007.mp4' not in a             # C только в банке
    assert counts == {'confirmed': 1, 'auto': 2, 'hint': 2, 'none': 2, 'new_groups': 1}
    assert tm.tile_label(a, '0004.mp4')[0] == tm.LABEL_HINT

    # смешанная группа (подтверждены два разных атлета) - всё на проверку
    data = {'attempts': {}}
    da.set_attempt(data, '0001.mp4', 'A', tm.CONFIRMED)
    da.set_attempt(data, '0002.mp4', 'B', tm.CONFIRMED)
    tm.apply_suggestions(data, profiles, banks, names)
    assert data['attempts']['0003.mp4']['level'] == 'hint'

    # привязанная группа, но попытка сама ближе к другому - «X?», не авто
    data = {'attempts': {}}
    da.set_attempt(data, '0001.mp4', 'A', tm.CONFIRMED)
    banks2 = dict(banks, A={'name': 'A', 'vest': [bases['B']], 'boat': [np.eye(18)[9]]})
    tm.apply_suggestions(data, profiles, banks2, names)
    assert data['attempts']['0002.mp4'] == {'athlete': 'A', 'status': tm.SUGGESTED,
                                            'sim': data['attempts']['0002.mp4']['sim'],
                                            'level': 'hint'}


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


def test_old_profiles_not_compared():
    """Профиль старой версии (без version) с банками не сравнивается:
    ни подсказок, ни кандидатов в меню; в ленту/библиотеку не идёт."""
    import ribbon_model as rm
    bases = {'A': _base(1)}
    banks = _banks(bases, {'A': 2}, ['A'])
    old = dict(_prof(bases['A'], 1, 2), version=None)
    assert tm.attempt_candidates(old, banks) == []
    data = {'attempts': {}}
    counts = tm.apply_suggestions(data, {'0001.mp4': old}, banks, ['0001.mp4'])
    assert data['attempts'] == {} and counts['auto'] == counts['hint'] == 0
    assert rm.build_cards(['c@1.00'], {'c@1.00': old}, {}, banks) == []
    assert ag.comparable({'x': old, 'y': _prof(bases['A'], 2, 2)}).keys() == {'y'}


def test_profile_version_matches_track_profile():
    import track_profile
    assert ag.PROFILE_VERSION == track_profile.PROFILE_VERSION


def test_clip_cards_source_and_naming(tmp_path):
    """Лента для клипов: группы клипов дня; сплошное имя группе без
    подтверждённых - только если правило по группам уже подписало её
    auto; новые люди - группы без кандидата; после именования группы
    пересчёт даёт авто привязанной группе."""
    import ribbon_model as rm
    bases = {'A': _base(1), 'B': _base(2), 'C': _base(3)}
    lib = AthleteLibrary(str(tmp_path))
    a = lib.create('A')
    for k in range(3):
        p = _prof(bases['A'], 100 + k, 2)
        lib.add_sample(a, p['vest'], p['boat'])
    profiles = {}
    for i, (who, boat) in enumerate([('A', 2)] * 3 + [('C', 15)] * 3):
        profiles[f'{i + 1:04d}.mp4'] = _prof(bases[who], i, boat)
    clips = sorted(profiles)
    names = {a: 'A'}
    day = {'attempts': {}}
    tm.apply_suggestions(day, profiles, lib.matching_banks(), clips, lib.canonical)
    cards = rm.clip_cards(clips, profiles, day['attempts'], lib.matching_banks(), names)
    by_members = {tuple(sorted(c['members'])): c for c in cards}
    a_card = by_members[('0001.mp4', '0002.mp4', '0003.mp4')]
    assert a_card['level'] == 'hint'          # без подтверждённых - не авто
    new = rm.new_people_cards(cards)
    assert [sorted(c['members']) for c in new] == [['0004.mp4', '0005.mp4', '0006.mp4']]

    # назвать новую группу (как в ленте): confirm + пересчёт по группам
    c_id, created = rm.resolve_athlete(lib, None, 'C')
    rm.confirm(lib, day, 'day', new[0]['members'][:1], profiles, c_id, created)
    tm.apply_suggestions(day, profiles, lib.matching_banks(), clips, lib.canonical)
    for n in new[0]['members'][1:]:
        assert day['attempts'][n] == {'athlete': c_id, 'status': tm.SUGGESTED,
                                      'sim': day['attempts'][n]['sim'], 'level': 'auto'}
    names[c_id] = 'C'
    cards = rm.clip_cards(clips, profiles, day['attempts'], lib.matching_banks(), names)
    assert rm.new_people_cards(cards) == []
    auto = [c for c in cards if c['level'] == 'auto']
    assert auto and all(c['athlete'] == c_id for c in auto)
