"""Привязки попыток дня к атлетам библиотеки (линия 2.x): athletes.yaml
в папке дня.

    {schema: 1,
     attempts: {<имя файла попытки>: {athlete: <uuid>,
                                      status: confirmed | suggested,
                                      sim: <float | None>,
                                      level: auto | hint}},   # у suggested
     migrated_from: [mapping.yaml, assignments.yaml]}   # после migrate_day

Атлет хранится по UUID библиотеки (athlete_library), имя для показа
берётся из библиотеки. Чистый Python + yaml, строк UI нет.
"""

import os
import tempfile

import yaml

FILE_NAME = 'athletes.yaml'
SCHEMA = 1
CONFIRMED = 'confirmed'
SUGGESTED = 'suggested'
STATUSES = (CONFIRMED, SUGGESTED)


def day_file(folder):
    return os.path.join(folder, FILE_NAME)


def load_day(folder):
    """-> {'schema', 'attempts': {...}, ...}; пустая структура, если
    файла нет."""
    data = None
    f = day_file(folder)
    if os.path.exists(f):
        with open(f, 'r', encoding='utf-8') as fh:
            data = yaml.safe_load(fh)
    data = data or {}
    data.setdefault('schema', SCHEMA)
    data['attempts'] = data.get('attempts') or {}
    return data


def save_day(folder, data):
    data = dict(data)
    data.setdefault('schema', SCHEMA)
    text = yaml.safe_dump(data, allow_unicode=True, default_flow_style=False,
                          sort_keys=False)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix='.tmp-', suffix='.yaml')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(text)
        os.replace(tmp, day_file(folder))
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def set_attempt(data, attempt, athlete_id, status, sim=None, level=None):
    if status not in STATUSES:
        raise ValueError(f'status must be one of {STATUSES}: {status}')
    data['attempts'][attempt] = {
        'athlete': athlete_id, 'status': status,
        'sim': None if sim is None else round(float(sim), 3)}
    if level is not None:
        data['attempts'][attempt]['level'] = level


def _attempt_key(path):
    """Ключ попытки - имя файла (mapping.yaml хранит пути относительно
    папки дня, на Windows - с обратными слешами)."""
    return os.path.basename(str(path).replace('\\', '/'))


def _read_yaml(path):
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as fh:
        return yaml.safe_load(fh)


def migrate_day(folder, library):
    """Однократный перенос mapping.yaml (подтверждённые) и assignments.yaml
    (предложенные) в athletes.yaml. Имена -> атлеты библиотеки
    (find_by_name или create). Старые файлы не трогаются; повторный
    вызов ничего не меняет. -> число перенесённых привязок."""
    from athlete_attribution import AthleteAttribution
    fix = AthleteAttribution.repair_mojibake

    data = load_day(folder)
    if data.get('migrated_from'):
        return 0
    mapping = _read_yaml(os.path.join(folder, 'mapping.yaml')) or {}
    assignments = _read_yaml(os.path.join(folder, 'assignments.yaml')) or {}
    if not mapping and not assignments and not os.path.exists(day_file(folder)):
        return 0

    def athlete(name):
        name = fix(str(name))
        return library.find_by_name(name) or library.create(name)

    count = 0
    for name, files in mapping.items():
        aid = athlete(name)   # атлет без файлов тоже переносится
        for f in files or []:
            key = _attempt_key(f)
            if key not in data['attempts']:
                set_attempt(data, key, aid, CONFIRMED)
                count += 1
    for attempt, a in assignments.items():
        key = _attempt_key(attempt)
        if key in data['attempts'] or not isinstance(a, dict) or not a.get('athlete'):
            continue
        set_attempt(data, key, athlete(a['athlete']), SUGGESTED, a.get('sim'))
        count += 1
    data['migrated_from'] = ['mapping.yaml', 'assignments.yaml']
    save_day(folder, data)
    return count


# === Уровень детализации групп дня (processing.yaml дня) ===

PROCESSING_FILE = 'processing.yaml'
GROUP_LEVEL_KEY = 'athletes_group_level'


def load_group_level(folder, default=None):
    """Положение ползунка «Группы: крупнее ... мельче» дня
    (processing.yaml: processing-config.athletes_group_level); дня без
    ключа или с мусором - default."""
    import athlete_groups as ag
    if default is None:
        default = ag.DEFAULT_GROUP_LEVEL
    path = os.path.join(folder, PROCESSING_FILE)
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            cfg = (yaml.safe_load(fh) or {}).get('processing-config') or {}
    except (OSError, yaml.YAMLError, AttributeError):
        return default
    if not isinstance(cfg, dict) or cfg.get(GROUP_LEVEL_KEY) is None:
        return default
    return ag.clamp_group_level(cfg.get(GROUP_LEVEL_KEY))


def save_group_level(folder, level):
    """Записывает уровень в processing.yaml дня, остальное не трогая."""
    import athlete_groups as ag
    path = os.path.join(folder, PROCESSING_FILE)
    config = {}
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as fh:
            config = yaml.safe_load(fh) or {}
    if not isinstance(config.get('processing-config'), dict):
        config['processing-config'] = {}
    config['processing-config'][GROUP_LEVEL_KEY] = ag.clamp_group_level(level)
    with open(path, 'w', encoding='utf-8') as fh:
        yaml.dump(config, fh, allow_unicode=True)
