"""Экспорт попыток по папкам атлетов (линия 2.x, issue #5), без tkinter
и строк UI.

«Экспорт в…» с опцией «по папкам атлетов» кладёт клип (+ превью jpg) в
<папка экспорта>/<имя атлета>/, попытки без уверенного имени - в папку
unknown (имя папки передаёт UI на языке интерфейса, «Без имени»).
В папку атлета идут подтверждённые попытки и подсказки уровня auto;
«Имя?» (hint) и без подсказки - в unknown.

Имя атлета только для показа: привязки остаются по uuid (athletes.yaml).
Имена папок безопасны для macOS/Windows/Linux (недопустимые символы,
зарезервированные имена Windows, точки/пробелы в конце); два разных
атлета с одним именем (или различающиеся только регистром) получают
«Имя (2)». Уже существующая в папке экспорта папка с тем же именем без
учёта регистра переиспользуется (повторный экспорт других дней в ту же
папку складывает попытки атлета вместе).
"""

import os
import re

import day_athletes as da

_INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_RESERVED = {'CON', 'PRN', 'AUX', 'NUL'} | {f'COM{i}' for i in range(1, 10)} \
    | {f'LPT{i}' for i in range(1, 10)}
MAX_LEN = 100
NAMED_LEVELS = ('auto',)   # подсказки, которые идут в папку атлета


def safe_folder_name(name, fallback='_'):
    """Имя папки из имени атлета: без недопустимых символов, без точек и
    пробелов по краям, не зарезервированное в Windows, не длиннее MAX_LEN."""
    s = _INVALID.sub('_', str(name or ''))
    s = re.sub(r'\s+', ' ', s).strip().strip('.').strip()
    s = s[:MAX_LEN].rstrip(' .')
    if not s or set(s) <= {'_'}:
        s = fallback
    if s.split('.')[0].upper() in _RESERVED:
        s = f'{s}_'
    return s


def attempt_athlete(day_attempts, name, canonical=None):
    """uuid атлета, в чью папку идёт попытка, или None (в unknown)."""
    a = (day_attempts or {}).get(name)
    if not a or not a.get('athlete'):
        return None
    if a.get('status') != da.CONFIRMED and a.get('level', 'auto') not in NAMED_LEVELS:
        return None
    return canonical(a['athlete']) if canonical else a['athlete']


def folder_names(athletes, unknown, existing=()):
    """Папки атлетов. athletes - {uuid: имя для показа}; unknown - имя
    папки попыток без имени; existing - имена папок, уже лежащих в папке
    экспорта (совпадение без учёта регистра - та же папка).
    -> {uuid: имя папки, None: папка unknown}."""
    existing = {e.casefold(): e for e in existing}
    taken = {}

    def claim(base, owner):
        cand, k = base, 1
        while cand.casefold() in taken and taken[cand.casefold()] != owner:
            k += 1
            cand = f'{base} ({k})'
        taken[cand.casefold()] = owner
        return existing.get(cand.casefold(), cand)

    out = {None: claim(safe_folder_name(unknown), None)}
    for aid, name in sorted(athletes.items(),
                            key=lambda kv: (str(kv[1]).casefold(), str(kv[0]))):
        out[aid] = claim(safe_folder_name(name), aid)
    return out


def plan(names, day_attempts, display, unknown, canonical=None, existing=()):
    """Раскладка попыток: {клип: имя подпапки}. display(uuid) -> имя
    атлета для показа (None - атлет забыт, попытка - в unknown)."""
    owners = {n: attempt_athlete(day_attempts, n, canonical) for n in names}
    shown = {}
    for aid in set(owners.values()) - {None}:
        nm = display(aid)
        if nm:
            shown[aid] = nm
    folders = folder_names(shown, unknown, existing)
    return {n: folders[aid if aid in shown else None] for n, aid in owners.items()}


def plan_summary(layout):
    """[(подпапка, попыток)] по убыванию числа попыток, затем по имени."""
    counts = {}
    for sub in layout.values():
        counts[sub] = counts.get(sub, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].casefold()))


def target_name(folder, name, src, prefix):
    """Имя файла в папке назначения, без перезаписи чужого: тот же файл
    (размер и время изменения как у src - уже экспортирован) -> (имя,
    False: копировать не нужно); занято другим - «<prefix>_<имя>», затем
    «<имя> (2)» и т.д. -> (имя файла, копировать ли)."""
    def same(path):
        try:
            a, b = os.stat(path), os.stat(src)
        except OSError:
            return False
        return a.st_size == b.st_size and int(a.st_mtime) == int(b.st_mtime)

    ext = os.path.splitext(name)[1]
    cands = [name]
    if prefix:
        cands.append(f'{prefix}_{name}')
    for cand in cands:
        path = os.path.join(folder, cand)
        if not os.path.exists(path):
            return cand, True
        if same(path):
            return cand, False
    base = os.path.splitext(cands[-1])[0]
    k = 2
    while True:
        cand = f'{base} ({k}){ext}'
        path = os.path.join(folder, cand)
        if not os.path.exists(path):
            return cand, True
        if same(path):
            return cand, False
        k += 1
