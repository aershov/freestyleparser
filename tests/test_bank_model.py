"""Обмен профилями атлетов: формат банка schema 2, импорт с подсказками
связей, порядок банков, выпуск новой версии и «Мой профиль»."""
import json

import numpy as np
import pytest

import athlete_library as al
import bank_model as bm
from athlete_library import AthleteLibrary


def vec(seed, boat_bin=0):
    rng = np.random.default_rng(seed)
    v = rng.random(al.VEST_DIM)
    b = np.zeros(al.BOAT_DIM)
    b[boat_bin] = 1.0
    return v, b


def near(v, seed, eps=0.01):
    rng = np.random.default_rng(seed)
    return v + eps * rng.random(len(v))


@pytest.fixture
def src(tmp_path):
    return AthleteLibrary(str(tmp_path / 'src'))


@pytest.fixture
def dst(tmp_path):
    return AthleteLibrary(str(tmp_path / 'dst'))


def test_bank_v2_has_per_sample_version_and_origin(src, tmp_path):
    a = src.create('Маша')
    src.add_sample(a, *vec(1))
    src.add_sample(a, *vec(2))
    p = str(tmp_path / 'b.npz')
    bid = src.export_bank([a], p, 'Клуб', 'Тренер')
    b = AthleteLibrary.read_bank(p)
    assert b['meta']['schema'] == al.BANK_SCHEMA and b['meta']['kind'] == 'bank'
    assert b['meta']['profile_version'] == al.PROFILE_VERSION
    assert list(b['feature_version']) == [al.FEATURE_VERSION] * 2
    assert list(b['origin']) == [src.library_id] * 2
    assert src.exports()[0]['bank_id'] == bid and src.exports()[0]['version'] == 1
    with np.load(p, allow_pickle=False) as d:   # без pickle
        assert d['origin'].dtype.kind == 'U'


def test_read_schema1_bank(tmp_path, dst):
    """Банк старого формата (без feature_version/origin у образцов)."""
    v, bt = vec(1)
    meta = {'bank_id': 'old', 'name': 'Old', 'author': 'x', 'version': 1,
            'feature_version': al.FEATURE_VERSION,
            'athletes': [{'id': 'p1', 'name': 'P', 'consent': None}]}
    p = tmp_path / 'old.npz'
    np.savez(p, meta=np.array(json.dumps(meta)), vest=v[None], boat=bt[None],
             quality=np.ones(1), athlete=np.zeros(1, dtype=np.int32))
    b = AthleteLibrary.read_bank(str(p))
    assert list(b['origin']) == ['old'] and b['meta']['kind'] == 'bank'
    dst.import_bank(str(p))
    assert set(dst.matching_banks()) == {'old:p1'}


def test_incompatible_samples_skipped(src, dst, tmp_path):
    a = src.create('A')
    src.add_sample(a, *vec(1))
    p = str(tmp_path / 'b.npz')
    bid = src.export_bank([a], p, 'B', 'me')
    with np.load(p) as d:
        arrays = {k: d[k] for k in d.files}
    arrays['feature_version'] = np.array(['other/v9'])
    np.savez(p, **arrays)
    bank = AthleteLibrary.read_bank(p)
    assert not bm.bank_samples_ok(bank)
    assert AthleteLibrary.bank_summary(bank)['compatible'] == 0
    dst.import_bank(p)
    assert dst.matching_banks() == {}
    assert dst.bank_athletes(bid)[0]['samples'] == 0


def test_bad_meta_rejected(tmp_path, dst):
    p = tmp_path / 'x.npz'
    np.savez(p, meta=np.array(json.dumps(['x'])), vest=np.zeros((0, al.VEST_DIM)),
             boat=np.zeros((0, al.BOAT_DIM)), quality=np.zeros(0),
             athlete=np.zeros(0, dtype=np.int32))
    with pytest.raises(al.BankFormatError):
        dst.import_bank(str(p))


def test_new_version_reuses_bank_id(src, dst, tmp_path):
    a, b = src.create('A'), src.create('B')
    src.add_sample(a, *vec(1))
    src.add_sample(b, *vec(2))
    p1, p2 = str(tmp_path / '1.npz'), str(tmp_path / '2.npz')
    bid = src.export_bank([a, b], p1, 'Клуб', 'me')
    assert bm.export_choices(src) == [(bid, 'Клуб', 1, 2)]
    src.export_bank([a], p2, 'Клуб', 'me', bank_id=bid)      # отзыв B
    assert AthleteLibrary.read_bank(p2)['meta']['version'] == 2
    dst.import_bank(p1)
    dst.import_bank(p2)
    assert set(dst.matching_banks()) == {f'{bid}:{a}'}
    assert bm.last_author(src) == 'me'


def test_my_profile_kind(src, tmp_path):
    a = src.create('Я')
    src.add_sample(a, *vec(1))
    with pytest.raises(ValueError):
        src.export_bank([a, a], str(tmp_path / 'x.npz'), 'n', 'm', kind='profile')
    p = str(tmp_path / 'me.npz')
    bid = src.export_bank([a], p, 'Я', 'Я', kind='profile')
    assert bm.profile_export_id(src, a) == bid
    assert bm.export_choices(src) == []
    src.export_bank([a], p, 'Я', 'Я', kind='profile', bank_id=bid)
    assert AthleteLibrary.read_bank(p)['meta']['version'] == 2


def test_suggest_links_reasons(src, dst, tmp_path):
    ids = {n: src.create(n) for n in ('Same', 'Twin', 'Stranger')}
    base = {n: vec(i + 1, i * 6) for i, n in enumerate(ids)}
    for n, aid in ids.items():
        src.add_sample(aid, *base[n])
    p = str(tmp_path / 'b.npz')
    bid = src.export_bank(list(ids.values()), p, 'B', 'me')

    same = dst.create('same')                         # то же имя (регистр)
    dst.add_sample(same, *vec(99, 12))
    twin = dst.create('Другое имя')                   # похожие образцы
    dst.add_sample(twin, near(base['Twin'][0], 5), base['Twin'][1])
    rows = {r['name']: r for r in bm.suggest_links(dst, AthleteLibrary.read_bank(p))}
    assert rows['Same']['reason'] == bm.SAME_NAME and rows['Same']['local'] == same
    assert rows['Twin']['reason'] == bm.SIMILAR and rows['Twin']['local'] == twin
    assert rows['Twin']['score'] >= bm.LINK_THRESHOLD
    assert rows['Stranger']['local'] is None

    dst.import_bank(p)
    choices = {r['id']: r['local'] for r in rows.values()}
    assert bm.apply_links(dst, bid, choices) == (2, 0)
    assert set(dst.matching_banks()) == {same, twin, f"{bid}:{ids['Stranger']}"}
    rows2 = {r['name']: r for r in bm.suggest_links(dst, AthleteLibrary.read_bank(p))}
    assert rows2['Same']['reason'] == bm.LINKED
    choices[ids['Same']] = None                       # снятая галочка
    assert bm.apply_links(dst, bid, choices) == (0, 1)
    assert f"{bid}:{ids['Same']}" in dst.matching_banks()
    linked = {r['name']: r['linked'] for r in dst.bank_athletes(bid)}
    assert linked == {'Same': None, 'Twin': twin, 'Stranger': None}


def test_own_profile_comes_back(src, tmp_path):
    a = src.create('Я')
    src.add_sample(a, *vec(1))
    p = str(tmp_path / 'me.npz')
    bid = src.export_bank([a], p, 'Я', 'Я', kind='profile')
    rows = bm.suggest_links(src, AthleteLibrary.read_bank(p))
    assert rows[0]['reason'] == bm.SAME_ID
    src.import_bank(p)
    assert set(src.matching_banks()) == {a}
    assert src.bank_athletes(bid)[0]['linked'] == a


def test_forward_bank_athlete_keeps_origin_and_dedups(tmp_path):
    """Клуб собирает «Мои профили» и раздаёт одним банком: источник
    образцов сохраняется; у получателя, у которого уже есть профиль
    этого человека, атлет клуба не дублируется."""
    masha = AthleteLibrary(str(tmp_path / 'masha'))
    m = masha.create('Маша')
    masha.add_sample(m, *vec(1))
    pm = str(tmp_path / 'masha.npz')
    masha.export_bank([m], pm, 'Маша', 'Маша', kind='profile')

    club = AthleteLibrary(str(tmp_path / 'club'))
    mb = club.import_bank(pm)
    pc = str(tmp_path / 'club.npz')
    club.export_bank([f'{mb}:{m}'], pc, 'Клуб', 'Тренер')
    b = AthleteLibrary.read_bank(pc)
    assert list(b['origin']) == [masha.library_id]
    assert b['meta']['athletes'][0]['id'] == m

    other = AthleteLibrary(str(tmp_path / 'other'))
    other.import_bank(pm)
    other.import_bank(pc)
    assert set(other.matching_banks()) == {f'{mb}:{m}'}


def test_same_as_of_author_dedups(tmp_path):
    """Автор банка связал своего атлета с атлетом другого банка - у
    получателя с обоими банками человек один."""
    a_lib = AthleteLibrary(str(tmp_path / 'a'))
    x = a_lib.create('X')
    a_lib.add_sample(x, *vec(1))
    p1 = str(tmp_path / '1.npz')
    b1 = a_lib.export_bank([x], p1, 'one', 'a')

    b_lib = AthleteLibrary(str(tmp_path / 'b'))
    b_lib.import_bank(p1)
    y = b_lib.create('X too')
    b_lib.add_sample(y, *vec(2))
    b_lib.link(y, b1, x)
    p2 = str(tmp_path / '2.npz')
    b2 = b_lib.export_bank([y], p2, 'two', 'b')

    dst = AthleteLibrary(str(tmp_path / 'dst'))
    dst.import_bank(p2)
    dst.import_bank(p1)
    assert set(dst.matching_banks()) == {f'{b2}:{y}'}


def test_move_bank_and_rows(src, dst, tmp_path):
    a = src.create('A')
    src.add_sample(a, *vec(1))
    ids = []
    for n in ('one', 'two', 'three'):
        p = str(tmp_path / f'{n}.npz')
        ids.append(src.export_bank([a], p, n, 'me'))
        dst.import_bank(p)
    assert dst.move_bank(ids[2], -1) == 1
    assert [r[1] for r in bm.bank_rows(dst)] == ['one', 'three', 'two']
    assert dst.move_bank(ids[0], -5) == 0
    assert dst.move_bank('nope', 1) is None
    assert bm.bank_rows(dst)[0][3:] == ('1', 1, 'bank')


def test_safe_filename():
    assert bm.safe_filename('Клуб: "Весна"/2026') == 'Клуб_ _Весна_2026.npz'
    assert bm.safe_filename('  ') == 'bank.npz'
