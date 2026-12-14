"""Движок групп «Атлеты дня» (athlete_groups) на синтетических профилях
и профили разметок скана (candidate_profiles.npz)."""
import os

import numpy as np
import pytest

import athlete_groups as ag

DIM = 1664


def _base(seed):
    v = np.random.default_rng(seed).normal(size=DIM)
    return v / np.linalg.norm(v)


def _attempt(base, k, noise=0.25, boat_bin=None):
    """Попытка атлета: его базовый вектор + шум (косинус к базе ~0.94)."""
    rng = np.random.default_rng(1000 + k)
    v = base + noise * rng.normal(size=DIM) / np.sqrt(DIM)
    b = np.zeros(18)
    if boat_bin is not None:
        b[boat_bin] = 1.0
    return {'vest': v / np.linalg.norm(v), 'boat': b}


@pytest.fixture
def day():
    """Три атлета: A - 6 попыток, B - 4, C - 2."""
    bases = {'A': _base(1), 'B': _base(2), 'C': _base(3)}
    profiles, truth = {}, {}
    k = 0
    for name, n, boat in (('A', 6, 2), ('B', 4, 9), ('C', 2, 15)):
        for _ in range(n):
            k += 1
            f = f'{k:04d}.mp4'
            profiles[f] = _attempt(bases[name], k, boat_bin=boat)
            truth[f] = name
    return bases, profiles, truth


def _banks(bases, names, boat=None):
    out = {}
    for n in names:
        b = np.zeros(18)
        if boat:
            b[boat[n]] = 1.0
        out[n] = {'name': n, 'vest': [bases[n]], 'boat': [b], 'source': 'local'}
    return out


def test_sim_matches_attempt_athlete_sim(day):
    from athlete_attribution import AthleteAttribution as AA
    _, profiles, _ = day
    aa = AA.__new__(AA)
    aa.W_REID, aa.W_BOAT = 1 - ag.W_BOAT, ag.W_BOAT
    names = sorted(profiles)
    S = ag.sim_matrix(profiles, names)
    for i, a in enumerate(names[:5]):
        for j, b in enumerate(names[:5]):
            if i == j:
                continue
            ab = aa.attempt_athlete_sim(profiles[a], {'vest': [profiles[b]['vest']],
                                                      'boat': [profiles[b]['boat']]})[0]
            ba = aa.attempt_athlete_sim(profiles[b], {'vest': [profiles[a]['vest']],
                                                      'boat': [profiles[a]['boat']]})[0]
            assert S[i, j] == pytest.approx((ab + ba) / 2)


def test_groups_by_athlete(day):
    _, profiles, truth = day
    groups = ag.group_attempts(profiles, threshold=0.85)
    assert [len(g['members']) for g in groups] == [6, 4, 2]
    for g in groups:
        assert len({truth[m] for m in g['members']}) == 1
        assert g['representative'] in g['members']
        assert 0 < g['cohesion'] <= 1


def test_groups_deterministic_and_edge_cases(day):
    _, profiles, _ = day
    rev = dict(reversed(list(profiles.items())))
    assert ag.group_attempts(profiles) == ag.group_attempts(rev)
    assert ag.group_attempts({}) == []
    one = {'x.mp4': profiles['0001.mp4']}
    assert ag.group_attempts(one) == [{'members': ['x.mp4'], 'representative': 'x.mp4',
                                       'cohesion': 1.0}]
    # порог выше любой похожести - каждая попытка своя группа
    assert len(ag.group_attempts(profiles, threshold=0.9999)) == len(profiles)


def test_suggest_auto_hint_none(day):
    bases, profiles, truth = day
    groups = ag.group_attempts(profiles, threshold=0.85)
    banks = _banks(bases, ['A', 'B'], boat={'A': 2, 'B': 9})
    s = ag.suggest_names(groups, profiles, banks)
    by = {truth[g['members'][0]]: r for g, r in zip(groups, s)}
    assert by['A']['level'] == ag.LEVEL_AUTO and by['A']['athlete'] == 'A'
    assert by['B']['level'] == ag.LEVEL_AUTO and by['B']['athlete'] == 'B'
    # C нет в библиотеке - не узнаём
    assert by['C']['level'] == ag.LEVEL_NONE and by['C']['athlete'] is None
    assert by['A']['score'] >= ag.AUTO_THRESHOLD


def test_suggest_hint_level_for_close_candidates(day):
    bases, profiles, truth = day
    groups = ag.group_attempts(profiles, threshold=0.85)
    a = next(g for g in groups if truth[g['members'][0]] == 'A')
    # «двойник» A чуть ниже по похожести: отрыв меньше AUTO_MARGIN
    twin = bases['A'] + 0.09 * bases['B']
    twin /= np.linalg.norm(twin)
    b = np.zeros(18)
    b[2] = 1.0
    banks = {'A': {'vest': [bases['A']], 'boat': [b]},
             'A2': {'vest': [twin], 'boat': [b]}}
    r = ag.suggest_names([a], profiles, banks)[0]
    assert r['candidate'] == 'A' and r['second'] == 'A2'
    assert r['score'] - r['second_score'] < ag.AUTO_MARGIN
    assert r['level'] in (ag.LEVEL_HINT, ag.LEVEL_NONE)
    if r['score'] - r['second_score'] >= ag.HINT_MARGIN:
        assert r['level'] == ag.LEVEL_HINT and r['athlete'] == 'A'


def test_roster_limits_candidates_and_flags_outside(day):
    bases, profiles, truth = day
    groups = ag.group_attempts(profiles, threshold=0.85)
    banks = _banks(bases, ['A', 'B', 'C'], boat={'A': 2, 'B': 9, 'C': 15})
    s = ag.suggest_names(groups, profiles, banks, roster={'A', 'B'})
    by = {truth[g['members'][0]]: r for g, r in zip(groups, s)}
    assert by['A']['athlete'] == 'A' and by['A']['not_in_roster'] is None
    # группа C: в составе её нет -> none, но она сильно похожа на C вне состава
    assert by['C']['level'] == ag.LEVEL_NONE
    assert by['C']['not_in_roster'] == 'C'


def test_next_group_hint(day):
    _, profiles, truth = day
    a = sorted(f for f in profiles if truth[f] == 'A')
    b = sorted(f for f in profiles if truth[f] == 'B')
    named = {'Анна': a[:3], 'Борис': b[:2]}
    assert ag.next_group_hint(named, {'members': a[3:]}, profiles)[0] == 'Анна'
    assert ag.next_group_hint(named, {'members': b[2:]}, profiles)[0] == 'Борис'
    assert ag.next_group_hint({}, {'members': a}, profiles) is None


REAL = os.path.expanduser('~/FreestyleParser-backup/accuracy/profiles_2026-08-22_code.npz')


@pytest.mark.skipif(not os.path.exists(REAL), reason='нет локальных профилей 2026-08-22')
def test_real_day_group_counts():
    """Числа групп совпадают с замером на 2026-08-22 (эталон 0006-0257
    без 0123/0258, профили track/v1, лодка 0.15): 37 / 49 / 64."""
    import yaml
    day = os.path.expanduser('~/Desktop/FreestyleParser/2026-08-22')
    with open(os.path.join(day, 'mapping.yaml'), encoding='utf-8') as fh:
        mp = yaml.safe_load(fh)
    conf = {os.path.basename(str(f)) for fs in mp.values() for f in fs or []}
    with np.load(REAL) as z:
        prof = {str(n): {'vest': z['vest'][i], 'boat': z['boat'][i]}
                for i, n in enumerate(z['names'])}
    prof = {f: p for f, p in prof.items()
            if f in conf and int(f[:4]) <= 257 and f != '0123.mp4'}
    assert len(prof) == 165
    assert [len(ag.group_attempts(prof, th)) for th in (0.86, 0.89, 0.92)] == [37, 49, 64]


# === candidate_profiles.npz ===

class _App:
    def __init__(self, folder):
        self.output_folder = str(folder)
        self._app_folder = str(folder)

    def log(self, *a, **k):
        pass


def test_candidate_profiles_roundtrip(tmp_path):
    from athlete_attribution import AthleteAttribution
    aa = AthleteAttribution(_App(tmp_path))
    v = np.ones(DIM) / np.sqrt(DIM)
    aa.set_candidate_profile('/src/00011.MTS', 12.345,
                             {'vest': v, 'boat': np.zeros(18), 'version': 'track/v1'})
    assert (tmp_path / 'candidate_profiles.npz').exists()
    aa2 = AthleteAttribution(_App(tmp_path))
    p = aa2.candidate_profile('/other/path/00011.MTS', 12.345)
    assert p is not None and p['version'] == 'track/v1'
    assert aa2.candidate_profile('/src/00011.MTS', 13.0) is None
