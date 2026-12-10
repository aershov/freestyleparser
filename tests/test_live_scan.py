"""Live-скан и разметки: номер разметки, дедуп кандидатов, candidates.yaml
туда-обратно, «выбрать все» сегментов по фильтру. Методы LiveScanMixin
вызываются на заглушке приложения без окна."""
import os
import sys
import threading
from types import SimpleNamespace

import pytest

import app as A
import i18n
import live_scan as L
from conftest import _Var


class FakeLiveApp(L.LiveScanMixin):
    get_relative_path = A.FreestyleParserApp.get_relative_path
    get_absolute_path = A.FreestyleParserApp.get_absolute_path
    _still_time = staticmethod(A.FreestyleParserApp._still_time)

    def __init__(self, folder):
        self.output_folder = str(folder)
        self.candidates_file = os.path.join(self.output_folder, 'candidates.yaml')
        self.candidates = []
        self.candidate_vars = {}
        self._candidates_lock = threading.RLock()
        self.athlete_segments = []
        self.selected_segments = set()
        self.processing = True
        self._active_slowmo_factor = 1
        self.need_update_attempts = False
        self.filter_var = _Var(i18n.tr('Все'))
        self.stills = []
        self.logs = []

    # --- заглушки приложения ---
    def log(self, msg, level=None):
        self.logs.append(str(msg))

    def _save_attempt_still(self, video_path, out_path, t_real, slowmo=1):
        self.stills.append((video_path, out_path, t_real))
        with open(out_path, 'wb') as f:
            f.write(b'jpg')
        return True


@pytest.fixture
def live(tmp_path):
    return FakeLiveApp(tmp_path)


def _attempt(src, start, end, thumb_t=None):
    return SimpleNamespace(source_video=src, start=start, end=end,
                           thumb_t=thumb_t)


@pytest.mark.parametrize('cand, expected', [
    ({'num': 7, 'thumbnail': '/x/cand_003.jpg'}, 7),
    ({'num': 0, 'thumbnail': '/x/cand_012.jpg'}, 12),   # старый candidates.yaml
    ({'thumbnail': None}, 0),
])
def test_candidate_num(live, cand, expected):
    assert live._candidate_num(cand) == expected


def test_on_candidate_found_skips_overlap(live):
    """Пересекающийся с уже найденным интервал того же файла - дубль."""
    live.on_candidate_found(_attempt('/v/a.MTS', 10.0, 20.0, thumb_t=12.0))
    live.on_candidate_found(_attempt('/v/a.MTS', 15.0, 25.0))   # дубль
    live.on_candidate_found(_attempt('/v/b.MTS', 15.0, 25.0))   # другой файл
    live.on_candidate_found(_attempt('/v/a.MTS', 20.0, 30.0))   # стык - не дубль
    assert [(c['file'], c['num']) for c in live.candidates] == \
        [('/v/a.MTS', 1), ('/v/b.MTS', 2), ('/v/a.MTS', 3)]
    # стоп-кадр - на thumb_t сканера, иначе на начале попытки
    assert [s[2] for s in live.stills] == [12.0, 15.0, 20.0]
    assert live.need_update_attempts


def test_candidates_yaml_roundtrip(live):
    live.on_candidate_found(_attempt(os.path.join(live.output_folder, 'a.MTS'),
                                     1.0, 5.0, thumb_t=2.0))
    live.on_candidate_found(_attempt(os.path.join(live.output_folder, 'b.MTS'),
                                     3.0, 9.0))
    live.candidates[1]['selected'] = False
    live.candidates[1]['status'] = 'cut'
    live.save_candidates()
    before = [dict(c) for c in live.candidates]
    live.load_candidates()
    assert live.candidates == before


def test_load_candidates_drops_missing_thumbs(live):
    live.on_candidate_found(_attempt('/v/a.MTS', 1.0, 5.0))
    live.on_candidate_found(_attempt('/v/a.MTS', 6.0, 9.0))
    live.save_candidates()
    os.remove(live.candidates[0]['thumbnail'])
    live.load_candidates()
    assert [c['num'] for c in live.candidates] == [2]


@pytest.mark.parametrize('filt, expected', [
    ('Все', {'k1', 'k2', 'k3'}),
    ('Неизвестно', {'k3'}),
    ('На подтверждение', {'k2', 'k3'}),
    ('Вася', {'k1'}),
])
def test_select_all_segments_by_filter(live, filt, expected):
    live.update_cut_button_state = lambda: None
    live.athlete_segments = [
        {'key': 'k1', 'athlete': 'Вася', 'confirmed': True},
        {'key': 'k2', 'athlete': 'Петя'},
        {'key': 'k3'},
        {'key': 'k4', 'athlete': 'Вася', 'cut_as': '0001.mp4'},  # уже нарезан
    ]
    live.filter_var = _Var(i18n.tr(filt) if filt != 'Вася' else filt)
    live._select_all_segments(True)
    assert live.selected_segments == expected
    live._select_all_segments(False)
    assert live.selected_segments == set()


class _Btn:
    def __init__(self):
        self.cfg = {}

    def winfo_exists(self):
        return True

    def config(self, **kw):
        self.cfg.update(kw)


def _segment(live, key, src):
    return {'key': key, 'file': os.path.basename(src), 'source': src,
            'start': 2.0, 'end': 4.0, 'thumb_t': 3.0}


def test_cut_segments_use_full_source_path(live, tmp_path, monkeypatch):
    """Сегмент скана режется из полного пути 'source', а не из имени
    файла 'file' (иначе ffmpeg получает голое имя и падает)."""
    srcdir = tmp_path / 'card'
    srcdir.mkdir()
    src = str(srcdir / 'cam.MTS')
    open(src, 'wb').close()
    cut = []
    monkeypatch.setitem(sys.modules, 'splitter', SimpleNamespace(
        AttemptInfo=lambda src, start, end, number, *a, **k:
            SimpleNamespace(source_video=src, start=start, end=end, number=number)))
    live.athlete_segments = [_segment(live, 'k1', src)]
    live.selected_segments = {'k1'}
    live._segment_profiles = {}
    live.athlete_mapping = {}
    live.processing = True
    live.cut_running = True
    live.scan_running = False
    live.processing_params = {}
    live.root = SimpleNamespace(after=lambda ms, fn: None)
    live._next_attempt_number = lambda: 1
    live._load_profile_store = lambda: {}
    live._save_profile_store = lambda store: None
    live._save_segments = lambda: None
    live.refresh_auto_assignments = lambda store=None: None
    live.update_athlete_list = lambda: None
    live._cut_attempt_now = lambda info: cut.append(info.source_video) or True

    live.button_cut_selected = _Btn()
    live.update_cut_button_state()
    assert live.button_cut_selected.cfg['state'] == 'normal'

    live._cut_candidates_thread([], list(live.athlete_segments))
    assert cut == [src]
    assert live.athlete_segments[0]['cut_as'] == '0001.mp4'


def test_cut_button_no_sources(live):
    live.athlete_segments = [_segment(live, 'k1', '/nowhere/cam.MTS')]
    live.selected_segments = {'k1'}
    live.button_cut_selected = _Btn()
    live.update_cut_button_state()
    assert live.button_cut_selected.cfg['state'] == 'disabled'


def test_candidate_num_after_clearing_pending(live):
    """После очистки ненарезанных новый номер - после максимального
    оставшегося: превью нарезанной разметки не перезаписывается."""
    for s in (1.0, 10.0, 20.0):
        live.on_candidate_found(_attempt('/v/a.MTS', s, s + 5))
    live.candidates[2]['status'] = 'cut'
    live.candidates = [c for c in live.candidates if c['status'] != 'pending']
    live.on_candidate_found(_attempt('/v/a.MTS', 40.0, 45.0))
    assert [c['num'] for c in live.candidates] == [3, 4]
    assert live.candidates[1]['thumbnail'].endswith('cand_004.jpg')
