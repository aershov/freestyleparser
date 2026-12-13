"""Редактор зоны входа без Tk: канва - заглушка."""
from processing_ui import ProcessingBlocksMixin


class _Canvas:
    def __init__(self):
        self.items = []

    def delete(self, tag):
        self.items = [i for i in self.items if i[0] != tag]

    def create_oval(self, *a, tags=None, **k):
        self.items.append((tags, 'oval'))

    def create_line(self, *a, tags=None, **k):
        self.items.append((tags, 'line'))

    def focus_set(self):
        pass


class _Ev:
    def __init__(self, x, y):
        self.x, self.y = x, y


def _app():
    a = ProcessingBlocksMixin.__new__(type('A', (ProcessingBlocksMixin,), {}))
    a.canvas = _Canvas()
    a._canvas_img_rect = (0, 0, 200, 100)
    a.entry_zone, a.zone_points, a.drawing_zone = None, [], False
    a.drawing_polygon = a.dragging = False
    a.logs = []
    a.log = lambda m, *k: a.logs.append(m)
    return a


def test_unfinished_zone_is_committed_before_scan():
    """Накликал 4 точки и сразу запустил скан (без двойного клика) - зона
    не теряется молча (раньше сохранялась прежняя)."""
    a = _app()
    a.entry_zone = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]
    a.start_entry_zone()
    for p in [(20, 50), (180, 50), (180, 100), (20, 100)]:
        a.on_click(_Ev(*p))
    a.commit_pending_zone()
    assert a.entry_zone == [[10.0, 50.0], [90.0, 50.0], [90.0, 100.0], [10.0, 100.0]]
    assert not a.drawing_zone


def test_click_near_first_point_closes_zone():
    a = _app()
    a.start_entry_zone()
    for p in [(20, 50), (180, 50), (180, 100), (22, 52)]:
        a.on_click(_Ev(*p))
    assert not a.drawing_zone and len(a.entry_zone) == 3


def test_too_few_points_keep_previous_zone():
    a = _app()
    prev = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]
    a.entry_zone = prev
    a.start_entry_zone()
    a.on_click(_Ev(20, 50))
    a.commit_pending_zone()
    assert a.entry_zone == prev and not a.drawing_zone
