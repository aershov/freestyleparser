"""Ползунок детализации групп атлетов: порог группировки как параметр,
уровень дня в processing.yaml, cannot-link для разных подтверждённых."""
import numpy as np
import yaml

import athlete_groups as ag
import day_athletes as da
import ribbon_model as rm

DIM = 1664


def _base(seed):
    v = np.random.default_rng(seed).normal(size=DIM)
    return v / np.linalg.norm(v)


def _prof(v, boat_bin=3):
    b = np.zeros(18)
    b[boat_bin] = 1.0
    return {'vest': v / np.linalg.norm(v), 'boat': b, 'version': 'track/v1'}


def _close_pair_day():
    """Два «атлета» почти одинаковых (косинус ~0.9) по 3 попытки."""
    common = _base(1)
    out = {}
    for name, seed in (('P', 2), ('Q', 3)):
        own = _base(seed)
        for k in range(3):
            noise = np.random.default_rng(100 * seed + k).normal(size=DIM) / np.sqrt(DIM)
            out[f'{name}{k}.mp4'] = _prof(common + 0.35 * own + 0.1 * noise)
    return out


def test_levels_and_threshold_param():
    assert ag.GROUP_LEVELS == (0.80, 0.83, 0.86, 0.89, 0.92)
    assert ag.level_threshold(ag.DEFAULT_GROUP_LEVEL) == ag.GROUP_THRESHOLD == 0.89
    assert ag.clamp_group_level(-3) == 0 and ag.clamp_group_level(9) == 4
    assert ag.clamp_group_level('x') == ag.clamp_group_level(None) == 3
    prof = _close_pair_day()
    coarse = ag.group_attempts(prof, threshold=ag.level_threshold(0))
    fine = ag.group_attempts(prof, threshold=ag.level_threshold(4))
    assert len(coarse) == 1      # 0.80: две похожие группы склеены
    assert len(fine) >= 2        # 0.92: раздельно
    assert len(coarse) <= len(ag.group_attempts(prof, threshold=0.89)) <= len(fine)


def test_cannot_link_labels():
    prof = _close_pair_day()
    labels = {'P0.mp4': 'uuid-p', 'Q0.mp4': 'uuid-q'}
    groups = ag.group_attempts(prof, threshold=0.5, labels=labels)
    for g in groups:
        assert not {'P0.mp4', 'Q0.mp4'} <= set(g['members'])
    # одинаковые метки не мешают
    same = ag.group_attempts(prof, threshold=0.5, labels={'P0.mp4': 'x', 'Q0.mp4': 'x'})
    assert len(same) == 1
    # без меток - одна группа
    assert len(ag.group_attempts(prof, threshold=0.5)) == 1


def test_ribbon_keeps_confirmed_apart_at_coarsest():
    prof = _close_pair_day()
    keys = sorted(prof)
    data = {'attempts': {}}
    rm.assign(data, ['P0.mp4'], 'uuid-p')
    rm.assign(data, ['Q0.mp4'], 'uuid-q')
    for level in range(len(ag.GROUP_LEVELS)):
        cards = rm.build_cards(keys, prof, data['attempts'], {}, {'uuid-p': 'P',
                               'uuid-q': 'Q'}, threshold=ag.level_threshold(level),
                               separate=['P1.mp4'])
        by = rm.member_index(cards)
        assert by['P0.mp4'] is not by['Q0.mp4']
        assert by['P0.mp4']['level'] == by['Q0.mp4']['level'] == rm.CONFIRMED
        assert by['P1.mp4']['members'] == ['P1.mp4']   # «✗ не он» - всегда отдельно
    clips = rm.clip_cards(keys, prof, data['attempts'], {}, threshold=0.80,
                          separate=['P1.mp4'])
    by = rm.member_index(clips)
    assert by['P0.mp4'] is not by['Q0.mp4']
    assert data['attempts']['P0.mp4']['status'] == rm.CONFIRMED


def test_group_level_saved_per_day(tmp_path):
    assert da.load_group_level(str(tmp_path)) == 3          # нет processing.yaml
    cfg = {'processing-config': {'roi_mode': 'rectangle', 'params': {'scan_threshold': 0.3}}}
    (tmp_path / 'processing.yaml').write_text(yaml.dump(cfg), encoding='utf-8')
    assert da.load_group_level(str(tmp_path)) == 3          # старый день без ключа
    da.save_group_level(str(tmp_path), 1)
    assert da.load_group_level(str(tmp_path)) == 1
    saved = yaml.safe_load((tmp_path / 'processing.yaml').read_text(encoding='utf-8'))
    assert saved['processing-config']['params'] == {'scan_threshold': 0.3}
    assert saved['processing-config']['athletes_group_level'] == 1
    da.save_group_level(str(tmp_path), 42)
    assert da.load_group_level(str(tmp_path)) == 4
    (tmp_path / 'processing.yaml').write_text('processing-config:\n  athletes_group_level: abc\n',
                                              encoding='utf-8')
    assert da.load_group_level(str(tmp_path)) == 3


def test_app_config_roundtrip(day_app):
    """processing.yaml дня: уровень читается при загрузке и не теряется
    при полной перезаписи конфигурации."""
    app = day_app
    app.athletes_group_level = 0
    app.save_processing_config()
    app.athletes_group_level = None
    app.load_processing_config()
    assert app.athletes_group_level == 0
