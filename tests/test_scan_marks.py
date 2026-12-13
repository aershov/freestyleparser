"""Разметки и сегменты скана: номер разметки, дедуп кандидатов, candidates.yaml
туда-обратно, «выбрать все» сегментов по фильтру. Методы ScanMarksMixin
вызываются на заглушке приложения без окна."""
import os
import sys
import threading
from types import SimpleNamespace

import pytest

import app as A
import i18n
import scan_marks as L
from conftest import _Var


class FakeMarksApp(L.ScanMarksMixin):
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
def marks(tmp_path):
    return FakeMarksApp(tmp_path)


def _attempt(src, start, end, thumb_t=None):
    return SimpleNamespace(source_video=src, start=start, end=end,
                           thumb_t=thumb_t)


@pytest.mark.parametrize('cand, expected', [
    ({'num': 7, 'thumbnail': '/x/cand_003.jpg'}, 7),
    ({'num': 0, 'thumbnail': '/x/cand_012.jpg'}, 12),   # старый candidates.yaml
    ({'thumbnail': None}, 0),
])
def test_candidate_num(marks, cand, expected):
    assert marks._candidate_num(cand) == expected


def test_on_candidate_found_skips_overlap(marks):
    """Без разделения по атлетам: пересекающийся с уже найденным интервал
    того же файла - дубль."""
    marks.processing_params = {'split_athletes': 0.0}
    marks.on_candidate_found(_attempt('/v/a.MTS', 10.0, 20.0, thumb_t=12.0))
    marks.on_candidate_found(_attempt('/v/a.MTS', 15.0, 25.0))   # дубль
    marks.on_candidate_found(_attempt('/v/b.MTS', 15.0, 25.0))   # другой файл
    marks.on_candidate_found(_attempt('/v/a.MTS', 20.0, 30.0))   # стык - не дубль
    assert [(c['file'], c['num']) for c in marks.candidates] == \
        [('/v/a.MTS', 1), ('/v/b.MTS', 2), ('/v/a.MTS', 3)]
    # стоп-кадр - на thumb_t сканера, иначе на начале попытки
    assert [s[2] for s in marks.stills] == [12.0, 15.0, 20.0]
    assert marks.need_update_attempts


def test_on_candidate_found_keeps_second_athlete(marks):
    """С разделением по атлетам попытки разных атлетов пересекаются:
    дубль - только почти совпадающая зона (повторный скан)."""
    marks.processing_params = {'split_athletes': 1.0}
    marks.on_candidate_found(_attempt('/v/a.MTS', 10.0, 50.0))   # атлет A
    marks.on_candidate_found(_attempt('/v/a.MTS', 40.0, 90.0))   # B зашёл, A ушёл
    marks.on_candidate_found(_attempt('/v/a.MTS', 20.0, 30.0))   # B заходил внутри A
    marks.on_candidate_found(_attempt('/v/a.MTS', 11.0, 49.0))   # пересканирование A
    assert [(c['start'], c['end']) for c in marks.candidates] == \
        [(10.0, 50.0), (40.0, 90.0), (20.0, 30.0)]


def test_candidates_yaml_roundtrip(marks):
    marks.on_candidate_found(_attempt(os.path.join(marks.output_folder, 'a.MTS'),
                                     1.0, 5.0, thumb_t=2.0))
    marks.on_candidate_found(_attempt(os.path.join(marks.output_folder, 'b.MTS'),
                                     3.0, 9.0))
    marks.candidates[1]['selected'] = False
    marks.candidates[1]['status'] = 'cut'
    marks.save_candidates()
    before = [dict(c) for c in marks.candidates]
    marks.load_candidates()
    assert marks.candidates == before


def test_load_candidates_drops_missing_thumbs(marks):
    marks.on_candidate_found(_attempt('/v/a.MTS', 1.0, 5.0))
    marks.on_candidate_found(_attempt('/v/a.MTS', 6.0, 9.0))
    marks.save_candidates()
    os.remove(marks.candidates[0]['thumbnail'])
    marks.load_candidates()
    assert [c['num'] for c in marks.candidates] == [2]


@pytest.mark.parametrize('filt, expected', [
    ('Все', {'k1', 'k2', 'k3'}),
    ('Неизвестно', {'k3'}),
    ('На подтверждение', {'k2', 'k3'}),
    ('Вася', {'k1'}),
])
def test_select_all_segments_by_filter(marks, filt, expected):
    marks.update_cut_button_state = lambda: None
    marks.athlete_segments = [
        {'key': 'k1', 'athlete': 'Вася', 'confirmed': True},
        {'key': 'k2', 'athlete': 'Петя'},
        {'key': 'k3'},
        {'key': 'k4', 'athlete': 'Вася', 'cut_as': '0001.mp4'},  # уже нарезан
    ]
    marks.filter_var = _Var(i18n.tr(filt) if filt != 'Вася' else filt)
    marks._select_all_segments(True)
    assert marks.selected_segments == expected
    marks._select_all_segments(False)
    assert marks.selected_segments == set()


class _Btn:
    def __init__(self):
        self.cfg = {}

    def winfo_exists(self):
        return True

    def config(self, **kw):
        self.cfg.update(kw)


def _segment(marks, key, src):
    return {'key': key, 'file': os.path.basename(src), 'source': src,
            'start': 2.0, 'end': 4.0, 'thumb_t': 3.0}


def test_cut_segments_use_full_source_path(marks, tmp_path, monkeypatch):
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
    marks.athlete_segments = [_segment(marks, 'k1', src)]
    marks.selected_segments = {'k1'}
    marks._segment_profiles = {}
    marks.athlete_mapping = {}
    marks.processing = True
    marks.cut_running = True
    marks.scan_running = False
    marks.processing_params = {}
    marks.root = SimpleNamespace(after=lambda ms, fn: None)
    marks.post_ui = lambda fn: None
    marks._next_attempt_number = lambda: 1
    marks._load_profile_store = lambda: {}
    marks._save_profile_store = lambda store: None
    marks._save_segments = lambda: None
    marks.refresh_auto_assignments = lambda store=None: None
    marks.update_athlete_list = lambda: None
    marks._cut_attempt_now = lambda info: cut.append(info.source_video) or True

    marks.button_cut_selected = _Btn()
    marks.update_cut_button_state()
    assert marks.button_cut_selected.cfg['state'] == 'normal'

    marks._cut_candidates_thread([], list(marks.athlete_segments))
    assert cut == [src]
    assert marks.athlete_segments[0]['cut_as'] == '0001.mp4'


def test_cut_button_no_sources(marks):
    marks.athlete_segments = [_segment(marks, 'k1', '/nowhere/cam.MTS')]
    marks.selected_segments = {'k1'}
    marks.button_cut_selected = _Btn()
    marks.update_cut_button_state()
    assert marks.button_cut_selected.cfg['state'] == 'disabled'


def test_candidate_num_after_clearing_pending(marks):
    """После очистки ненарезанных новый номер - после максимального
    оставшегося: превью нарезанной разметки не перезаписывается."""
    for s in (1.0, 10.0, 20.0):
        marks.on_candidate_found(_attempt('/v/a.MTS', s, s + 5))
    marks.candidates[2]['status'] = 'cut'
    marks.candidates = [c for c in marks.candidates if c['status'] != 'pending']
    marks.on_candidate_found(_attempt('/v/a.MTS', 40.0, 45.0))
    assert [c['num'] for c in marks.candidates] == [3, 4]
    assert marks.candidates[1]['thumbnail'].endswith('cand_004.jpg')
