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
    return {'vest': v / np.linalg.norm(v), 'boat': b, 'version': 'track/v1'}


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


def test_confirmed_cards_merge(day):
    bases, boats, profiles, truth, keys = day
    a_keys = [k for k in keys if truth[k] == 'A']
    data = {'attempts': {}}
    # две «группы» A названы одним именем - одна карточка
    rm.assign(data, a_keys[:2], 'uuid-a')
    rm.assign(data, a_keys[2:], 'uuid-a')
    cards = rm.build_cards(keys, profiles, data['attempts'], _bank(bases, boats, 'B'),
                           names={'uuid-a': 'Анна'}, threshold=0.85)
    first = cards[0]
    assert first['level'] == rm.CONFIRMED and first['name'] == 'Анна'
    assert sorted(first['members']) == sorted(a_keys)
    # подтверждённые без отметок - состав не ограничен: B узнаётся
    b = next(c for c in cards if truth[c['members'][0]] == 'B')
    assert b['level'] == ag.LEVEL_AUTO and b['name'] == 'B'


def test_roster_from_checked_named_cards(day):
    bases, boats, profiles, truth, keys = day
    a_keys = [k for k in keys if truth[k] == 'A']
    b_keys = [k for k in keys if truth[k] == 'B']
    c_keys = [k for k in keys if truth[k] == 'C']
    banks = _bank(bases, boats, 'A', 'B', 'C')
    # ничего с именем не отмечено - кандидаты из всей библиотеки
    cards = rm.build_cards(keys, profiles, {}, banks, selected=set(), threshold=0.85)
    assert [c['level'] for c in cards] == [ag.LEVEL_AUTO] * 3
    # отмечены A (auto) и B (auto) - состав {A, B}: C вне состава
    sel = set(a_keys) | set(b_keys)
    cards = rm.build_cards(keys, profiles, {}, banks, selected=sel, threshold=0.85)
    by = {truth[c['members'][0]]: c for c in cards}
    assert by['A']['level'] == by['B']['level'] == ag.LEVEL_AUTO
    assert by['C']['level'] == ag.LEVEL_NONE and by['C']['maybe'] == ('C', 'C')
    # меню - из всей библиотеки
    assert by['C']['candidates'][0][0] == 'C'
    # подтверждённая и отмеченная карточка тоже в составе
    data = {'attempts': {}}
    rm.assign(data, c_keys, 'C')
    cards = rm.build_cards(keys, profiles, data['attempts'], banks,
                           names={'C': 'Света'}, selected=set(c_keys) | set(a_keys),
                           threshold=0.85)
    by = {truth[c['members'][0]]: c for c in cards}
    assert by['C']['level'] == rm.CONFIRMED
    assert by['B']['level'] == ag.LEVEL_NONE and by['B']['maybe'] == ('B', 'B')
    assert rm.roster_of([], [], [], None) == set()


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
    assert rm.resolve_athlete(lib, local, 'Анна') == (local, False)
    assert rm.resolve_athlete(lib, None, 'анна') == (local, False)  # по имени
    new, created = rm.resolve_athlete(lib, None, 'Борис')
    assert created and new != local and lib.name(new) == 'Борис'
    linked, created = rm.resolve_athlete(lib, 'bank1:x9', 'Вера')   # из банка
    assert created
    assert lib.athletes()[linked]['same_as'] == [{'bank': 'bank1', 'id': 'x9'}]
    a_keys = [k for k in keys if truth[k] == 'A']
    best = rm.best_samples(profiles, a_keys, 3)
    assert len(best) == 3 and all(k in a_keys for k, _ in best)
    assert best[0][1] >= best[-1][1]
    assert rm.best_samples(profiles, a_keys[:1], 3) == [(a_keys[0], 1.0)]
    assert rm.best_samples(profiles, [], 3) == []


def test_confirm_and_reset_remove_group_samples(tmp_path, day):
    *_, profiles, truth, keys = day
    lib = AthleteLibrary(str(tmp_path / 'app'))
    data = {'attempts': {}}
    a_keys = [k for k in keys if truth[k] == 'A']
    # существующий атлет со своим образцом из другого дня
    anna = lib.create('Анна')
    lib.add_sample(anna, profiles[a_keys[0]]['vest'], None, source='old-day/x@1.00')
    added = rm.confirm(lib, data, 'day1', a_keys[:3], profiles, anna, False)
    assert added == 3 and lib.sample_count(anna) == 4
    assert 'created_athletes' not in data
    removed, forgotten = rm.reset(data, a_keys[:3], lib, 'day1')
    assert (removed, forgotten) == (3, []) and lib.sample_count(anna) == 1
    assert data['attempts'] == {}

    # новый атлет из ленты: после сброса без образцов - удаляется
    new, created = rm.resolve_athlete(lib, None, 'Новенький')
    rm.confirm(lib, data, 'day1', a_keys[3:], profiles, new, created)
    assert data['created_athletes'] == [new]
    assert lib.sample_count(new) == len(a_keys[3:])
    removed, forgotten = rm.reset(data, a_keys[3:], lib, 'day1')
    assert forgotten == [new] and new not in lib.athletes()
    assert 'created_athletes' not in data


def test_reset_keeps_created_athlete_still_used(tmp_path, day):
    *_, profiles, truth, keys = day
    lib = AthleteLibrary(str(tmp_path / 'app'))
    data = {'attempts': {}}
    a_keys = [k for k in keys if truth[k] == 'A']
    new, created = rm.resolve_athlete(lib, None, 'Новенький')
    rm.confirm(lib, data, 'day1', a_keys[:2], profiles, new, created)
    rm.confirm(lib, data, 'day1', a_keys[2:], profiles, new, False)
    removed, forgotten = rm.reset(data, a_keys[:2], lib, 'day1')
    # другая группа дня ещё подтверждена этим атлетом - он остаётся
    assert removed == 2 and forgotten == [] and new in lib.athletes()
    assert data['created_athletes'] == [new]
    # без library - только снятие подтверждения
    assert rm.reset(data, a_keys[2:]) == (0, [])


def test_outliers_find_other_person(day):
    """В подтверждённого A попали две разметки B - это выбросы,
    похожие на B больше, чем на A."""
    *_, profiles, truth, keys = day
    a_keys = [k for k in keys if truth[k] == 'A']
    b_keys = [k for k in keys if truth[k] == 'B']
    c_keys = [k for k in keys if truth[k] == 'C']
    mixed = a_keys + b_keys[:2]
    out = rm.outliers(profiles, mixed, {'B': b_keys[2:], 'C': c_keys})
    assert sorted(out) == sorted(b_keys[:2])
    own, label, sim = out[b_keys[0]]
    assert own < rm.OUTLIER_SIM and label == 'B' and sim > own
    # чистая группа и группа из 2 - без выбросов
    assert rm.outliers(profiles, a_keys, {'B': b_keys}) == {}
    assert rm.outliers(profiles, a_keys[:1] + b_keys[:1], {}) == {}


def test_card_outliers_only_confirmed(day):
    *_, profiles, truth, keys = day
    a_keys = [k for k in keys if truth[k] == 'A']
    b_keys = [k for k in keys if truth[k] == 'B']
    cards = [{'id': 'athlete:a', 'members': a_keys + b_keys[:1], 'level': rm.CONFIRMED},
             {'id': 'group:b', 'members': b_keys[1:], 'level': ag.LEVEL_NONE}]
    rm.card_outliers(cards, profiles)
    assert list(cards[0]['outliers']) == [b_keys[0]]
    assert cards[0]['outliers'][b_keys[0]][1] == 'group:b'
    assert cards[1]['outliers'] == {}


def test_samples_skip_outliers(tmp_path, day):
    *_, profiles, truth, keys = day
    a_keys = [k for k in keys if truth[k] == 'A']
    b_keys = [k for k in keys if truth[k] == 'B']
    best = rm.best_samples(profiles, a_keys + b_keys[:1], 10)
    assert b_keys[0] not in [k for k, _ in best] and len(best) == len(a_keys)
    lib = AthleteLibrary(str(tmp_path / 'app'))
    anna = lib.create('Анна')
    data = {'attempts': {}}
    added = rm.confirm(lib, data, 'day1', a_keys[:3], profiles, anna, False,
                       exclude=[a_keys[0]])
    assert added == 2
    assert data['attempts'][a_keys[0]]['status'] == rm.CONFIRMED


def test_separate_key_gets_own_card(day):
    *_, profiles, truth, keys = day
    a_keys = [k for k in keys if truth[k] == 'A']
    cards = rm.build_cards(keys, profiles, {}, {}, threshold=0.85)
    assert any(set(a_keys) <= set(c['members']) for c in cards)
    cards = rm.build_cards(keys, profiles, {}, {}, threshold=0.85, separate=[a_keys[0]])
    own = [c for c in cards if a_keys[0] in c['members']]
    assert len(own) == 1 and own[0]['members'] == [a_keys[0]]
    assert any(set(a_keys[1:]) <= set(c['members']) for c in cards)
