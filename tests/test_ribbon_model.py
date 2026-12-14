"""Модель ленты «Атлеты дня» (ribbon_model): карточки, состав,
подтверждение имени, перенос при нарезке."""
import numpy as np
import pytest

import athlete_groups as ag
import day_athletes as da
import ribbon_model as rm
from athlete_library import AthleteLibrary

DIM = 1664


def _base(seed):
    v = np.random.default_rng(seed).normal(size=DIM)
    return v / np.linalg.norm(v)


def _prof(base, k, boat_bin):
    v = base + 0.25 * np.random.default_rng(1000 + k).normal(size=DIM) / np.sqrt(DIM)
    b = np.zeros(18)
    b[boat_bin] = 1.0
    return {'vest': v / np.linalg.norm(v), 'boat': b}


@pytest.fixture
def day():
    """Разметки трёх атлетов: A - 5, B - 3, C - 2 (ключи «исходник@начало»)."""
    bases = {'A': _base(1), 'B': _base(2), 'C': _base(3)}
    boats = {'A': 2, 'B': 9, 'C': 15}
    profiles, truth, keys = {}, {}, []
    k = 0
    for name, n in (('A', 5), ('B', 3), ('C', 2)):
        for _ in range(n):
            k += 1
            key = rm.cand_key(f'/card/0000{k % 3}.MTS', 10.0 * k)
            profiles[key] = _prof(bases[name], k, boats[name])
            truth[key] = name
            keys.append(key)
    return bases, boats, profiles, truth, keys


def _bank(bases, boats, *names):
    out = {}
    for n in names:
        b = np.zeros(18)
        b[boats[n]] = 1.0
        out[n] = {'name': n, 'vest': [bases[n]], 'boat': [b], 'source': 'local'}
    return out


def test_cand_key_matches_attribution():
    from athlete_attribution import AthleteAttribution
    assert rm.cand_key('/a/b/00011.MTS', 12.345) == \
        AthleteAttribution.candidate_profile_key('/a/b/00011.MTS', 12.345) == '00011.MTS@12.35'
    assert rm.is_cand_key('00011.MTS@12.35') and not rm.is_cand_key('0001.mp4')


def test_cards_levels_and_numbers(day):
    bases, boats, profiles, truth, keys = day
    keys_with_extra = keys + ['nope.MTS@1.00']   # разметка без профиля - не в ленте
    cards = rm.build_cards(keys_with_extra, profiles, {}, _bank(bases, boats, 'A'),
                           threshold=0.85)
    assert [len(c['members']) for c in cards] == [5, 3, 2]
    a, b, c = cards
    assert a['level'] == ag.LEVEL_AUTO and a['name'] == 'A' and a['athlete'] == 'A'
    assert a['candidates'][0][:2] == ('A', 'A')
    assert b['level'] == c['level'] == ag.LEVEL_NONE
    assert (b['number'], c['number']) == (1, 2) and b['name'] is None
    assert all(len({truth[m] for m in x['members']}) == 1 for x in cards)


def test_confirmed_cards_merge_and_roster(day):
    bases, boats, profiles, truth, keys = day
    a_keys = [k for k in keys if truth[k] == 'A']
    b_keys = [k for k in keys if truth[k] == 'B']
    data = {'attempts': {}}
    # две «группы» A названы одним именем - одна карточка
    rm.assign(data, a_keys[:2], 'uuid-a')
    rm.assign(data, a_keys[2:], 'uuid-a')
    banks = _bank(bases, boats, 'B', 'C')
    cards = rm.build_cards(keys, profiles, data['attempts'], banks,
                           names={'uuid-a': 'Анна'}, threshold=0.85)
    first = cards[0]
    assert first['level'] == rm.CONFIRMED and first['name'] == 'Анна'
    assert sorted(first['members']) == sorted(a_keys)
    # состав = {Анна}: B и C из библиотеки не предлагаются, но помечаются
    rest = {truth[c['members'][0]]: c for c in cards[1:]}
    assert rest['B']['level'] == ag.LEVEL_NONE
    assert rest['B']['maybe'] == ('B', 'B')
    assert rest['B']['candidates'] == [] or rest['B']['candidates'][0][0] == 'uuid-a'
    assert set(rest['B']['members']) == set(b_keys)


def test_similar_to_named_group(day):
    bases, boats, profiles, truth, keys = day
    a_keys = [k for k in keys if truth[k] == 'A']
    data = {'attempts': {}}
    rm.assign(data, a_keys[:2], 'uuid-a')
    # остальные попытки A - отдельной группой (порог выше похожести на названные)
    cards = rm.build_cards(keys, profiles, data['attempts'], {},
                           names={'uuid-a': 'Анна'}, threshold=0.999)
    rest_a = [c for c in cards[1:] if truth[c['members'][0]] == 'A']
    assert rest_a and all(c['similar_to'][:2] == ('uuid-a', 'Анна') for c in rest_a)


def test_check_state_and_counts(day):
    *_, keys = day
    card = {'members': keys[:3]}
    assert rm.card_check_state(card, set()) == 'none'
    assert rm.card_check_state(card, {keys[0]}) == 'some'
    assert rm.card_check_state(card, set(keys)) == 'all'
    assert rm.selection_counts([card, {'members': keys[3:5]}], {keys[0], keys[4]}) == (2, 5)


def test_assign_reset_transfer(tmp_path):
    data = da.load_day(str(tmp_path))
    rm.assign(data, ['00001.MTS@10.00', '00001.MTS@40.00'], 'uuid-a')
    da.save_day(str(tmp_path), data)
    data = da.load_day(str(tmp_path))
    assert data['attempts']['00001.MTS@10.00'] == {'athlete': 'uuid-a',
                                                    'status': 'confirmed', 'sim': None}
    assert rm.transfer_cut(data, '00001.MTS@10.00', '0007.mp4')
    assert '00001.MTS@10.00' not in data['attempts']
    assert data['attempts']['0007.mp4']['athlete'] == 'uuid-a'
    assert not rm.transfer_cut(data, 'none@1.00', '0008.mp4')
    rm.reset(data, ['00001.MTS@40.00'])
    assert list(data['attempts']) == ['0007.mp4']


def test_resolve_athlete_and_samples(tmp_path, day):
    *_, profiles, truth, keys = day
    lib = AthleteLibrary(str(tmp_path))
    local = lib.create('Анна')
    assert rm.resolve_athlete(lib, local, 'Анна') == local
    assert rm.resolve_athlete(lib, None, 'анна') == local          # по имени
    new = rm.resolve_athlete(lib, None, 'Борис')
    assert new != local and lib.name(new) == 'Борис'
    linked = rm.resolve_athlete(lib, 'bank1:x9', 'Вера')            # из банка
    assert lib.athletes()[linked]['same_as'] == [{'bank': 'bank1', 'id': 'x9'}]
    a_keys = [k for k in keys if truth[k] == 'A']
    best = rm.best_samples(profiles, a_keys, 3)
    assert len(best) == 3 and all(k in a_keys for k, _ in best)
    assert best[0][1] >= best[-1][1]
    assert rm.best_samples(profiles, a_keys[:1], 3) == [(a_keys[0], 1.0)]
    assert rm.best_samples(profiles, [], 3) == []
