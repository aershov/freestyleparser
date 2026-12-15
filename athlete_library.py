"""Библиотека атлетов (линия 2.x): личные атлеты, их образцы признаков
и подключённые банки (поделиться / банк клуба / общий банк).

Чистый Python + numpy + yaml: без tkinter и torch, строк UI здесь нет
(ошибки - исключения с полями, текст для пользователя формирует UI).

Раскладка в <app_folder>/athletes/:
    index.yaml        {schema: 1, library_id (uuid этого компьютера),
                       athletes: {<uuid>: {name, created, last_seen, is_me,
                                           same_as: [{bank, id}], consent?}},
                       banks: [{id, name, author, version, feature_version,
                                path, priority}],
                       exports: [{bank_id, name, author, version, kind,
                                  ids, date}] - выпущенные банки (новая
                                  версия того же банка = тот же bank_id),
                       migrations: {registry: {...}}}
    <uuid>.npz        образцы атлета: vest (N, 1664), boat (N, 18),
                      quality (N), feature_version (N), created (N),
                      source (N) - откуда образец ('' - неизвестно), чтобы
                      «Сбросить» в ленте мог убрать образцы своей группы
    banks/<id>.npz    импортированные банки (формат export_bank)

Ключ атлета - UUID, имя только для показа (атлетов можно переименовывать,
одинаковые имена не ломают привязки). Образцы банков не вливаются
в личных атлетов: связь «это тот же человек» - same_as.

Формат банка (.npz, один файл; schema 2, читается и schema 1):
    meta         json-строка: {schema, bank_id, name, author, version,
                 kind ('bank' | 'profile' - «Мой профиль», один атлет),
                 feature_version, profile_version, created,
                 athletes: [{id, name,
                             consent: null | {by, date, method, ...},
                             same_as: [{bank, id}]}]}
    vest, boat, quality   образцы (строки)
    athlete      индекс атлета в meta.athletes для каждого образца
    feature_version   версия признаков (модели) каждого образца
    origin       откуда образец: library_id компьютера, где он снят
                 (банки schema 1 - bank_id); при пересылке чужого атлета
                 дальше источник сохраняется
Атлет банка - UUID (у личного атлета - его uuid в библиотеке автора),
имя только для показа. Порядок сравнения: подписи дня -> личная
библиотека -> банки по priority; атлет банка, уже представленный выше
(тот же id или связь same_as), отдельно не идёт.
Банк читается без allow_pickle (файл может прийти от другого человека).
"""

import datetime
import json
import os
import shutil
import tempfile
import uuid

import numpy as np
import yaml

FEATURE_VERSION = 'hsv1152+osnet512+boat18/v1'
VEST_DIM = 1152 + 512   # HSV-гистограмма жилета/шлема + OSNet (как attempts_v2)
HSV_DIM = 1152          # первые HSV_DIM - гистограмма, дальше - OSNet
BOAT_DIM = 18           # hue-бины лодки
MAX_SAMPLES = 20        # образцов на атлета (лучшие по quality)
SCHEMA = 1
BANK_SCHEMA = 2
PROFILE_VERSION = 'track/v1'   # профили попыток, из которых образцы (athlete_groups)
BANK_KINDS = ('bank', 'profile')
LOCAL_SOURCE = 'local'


class LibraryError(Exception):
    """Базовая ошибка библиотеки атлетов."""


class UnknownAthleteError(LibraryError, KeyError):
    def __init__(self, athlete_id):
        super().__init__(f'unknown athlete: {athlete_id}')
        self.athlete_id = athlete_id


class BankFormatError(LibraryError):
    """Файл банка повреждён или не в формате export_bank."""


class BankVersionError(LibraryError):
    """Импорт банка, который уже подключён в той же или более новой версии."""

    def __init__(self, bank_id, installed, offered):
        super().__init__(f'bank {bank_id}: installed version {installed}, '
                         f'offered {offered} is not newer')
        self.bank_id = bank_id
        self.installed = installed
        self.offered = offered


def _now():
    return datetime.datetime.now().replace(microsecond=0).isoformat()


def _version_key(v):
    """Версия банка: int или строка вида '1.2.3' -> кортеж для сравнения."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return (int(v),)
    parts = []
    for p in str(v).strip().lstrip('vV').split('.'):
        try:
            parts.append(int(p))
        except ValueError:
            parts.append(0)
    while len(parts) > 1 and parts[-1] == 0:   # 1.0 == 1
        parts.pop()
    return tuple(parts) or (0,)


def _atomic_write(path, write):
    """write(fh) пишет в временный файл рядом, затем os.replace."""
    d = os.path.dirname(path) or '.'
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix='.tmp-', suffix=os.path.splitext(path)[1])
    try:
        with os.fdopen(fd, 'wb') as fh:
            write(fh)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _norm_samples(vests, boats):
    """Нормировка: vest по L2, boat по сумме."""
    return {'vest': [v / max(np.linalg.norm(v), 1e-9) for v in vests],
            'boat': [b / max(b.sum(), 1e-9) for b in boats]}


class AthleteLibrary:
    def __init__(self, app_folder):
        self.root = os.path.join(app_folder, 'athletes')
        self.index_file = os.path.join(self.root, 'index.yaml')
        self.banks_dir = os.path.join(self.root, 'banks')
        self._index = None
        self._bank_cache = {}       # bank_id -> загруженный банк
        self._matching_cache = None

    # === index.yaml ===

    @property
    def index(self):
        if self._index is None:
            self._index = self._load_index()
        return self._index

    def _load_index(self):
        idx = None
        if os.path.exists(self.index_file):
            with open(self.index_file, 'r', encoding='utf-8') as fh:
                idx = yaml.safe_load(fh)
        idx = idx or {}
        idx.setdefault('schema', SCHEMA)
        idx['athletes'] = idx.get('athletes') or {}
        idx['banks'] = idx.get('banks') or []
        idx['migrations'] = idx.get('migrations') or {}
        idx['exports'] = idx.get('exports') or []
        # объединённые атлеты: {старый uuid: uuid, в которого влит} -
        # привязки дней на старый uuid продолжают работать (canonical)
        idx['aliases'] = idx.get('aliases') or {}
        for a in idx['athletes'].values():
            a['same_as'] = a.get('same_as') or []
            a['is_me'] = bool(a.get('is_me', False))
        return idx

    def _save_index(self):
        data = yaml.safe_dump(self.index, allow_unicode=True,
                              default_flow_style=False, sort_keys=False)
        _atomic_write(self.index_file, lambda fh: fh.write(data.encode('utf-8')))
        self._matching_cache = None

    def _athlete(self, athlete_id):
        a = self.index['athletes'].get(athlete_id)
        if a is None:
            raise UnknownAthleteError(athlete_id)
        return a

    @property
    def library_id(self):
        """uuid этой библиотеки (источник её образцов в банках)."""
        lid = self.index.get('library_id')
        if not lid:
            lid = self.index['library_id'] = str(uuid.uuid4())
            self._save_index()
        return lid

    # === Атлеты ===

    def athletes(self):
        """{uuid: запись index.yaml} (копия)."""
        return {k: dict(v) for k, v in self.index['athletes'].items()}

    def name(self, athlete_id):
        return self._athlete(athlete_id)['name']

    def create(self, name):
        athlete_id = str(uuid.uuid4())
        now = _now()
        self.index['athletes'][athlete_id] = {
            'name': str(name).strip(), 'created': now, 'last_seen': None,
            'is_me': False, 'same_as': []}
        self._save_index()
        return athlete_id

    def rename(self, athlete_id, name):
        self._athlete(athlete_id)['name'] = str(name).strip()
        self._save_index()

    def forget(self, athlete_id):
        """Удаляет атлета, его образцы и ссылки same_as на него."""
        self._athlete(athlete_id)
        del self.index['athletes'][athlete_id]
        for a in self.index['athletes'].values():
            a['same_as'] = [s for s in a['same_as'] if s.get('id') != athlete_id]
        f = self._samples_file(athlete_id)
        if os.path.exists(f):
            os.remove(f)
        self._save_index()

    def canonical(self, athlete_id):
        """uuid с учётом объединений (merge); None - атлета нет (забыт)."""
        seen = set()
        aid = athlete_id
        while aid in self.index['aliases'] and aid not in seen:
            seen.add(aid)
            aid = self.index['aliases'][aid]
        return aid if aid in self.index['athletes'] else None

    def merge(self, keep_id, other_id):
        """Объединяет двух атлетов: образцы (лучшие MAX_SAMPLES), same_as,
        «это я» переходят к keep_id, other_id удаляется; привязки дней на
        other_id разрешаются через canonical."""
        if keep_id == other_id:
            return
        keep, other = self._athlete(keep_id), self._athlete(other_id)
        a, b = self._load_samples(keep_id), self._load_samples(other_id)
        s = {k: np.concatenate([a[k], b[k]]) for k in a}
        n = len(s['quality'])
        if n > MAX_SAMPLES:
            order = sorted(range(n), key=lambda i: (-s['quality'][i], -i))
            keep_idx = sorted(order[:MAX_SAMPLES])
            s = {k: v[keep_idx] for k, v in s.items()}
        if n:
            self._save_samples(keep_id, s)
        for ref in other['same_as']:
            if ref not in keep['same_as']:
                keep['same_as'].append(ref)
        keep['is_me'] = keep['is_me'] or other['is_me']
        seen = [x for x in (keep.get('last_seen'), other.get('last_seen')) if x]
        keep['last_seen'] = max(seen) if seen else None
        del self.index['athletes'][other_id]
        f = self._samples_file(other_id)
        if os.path.exists(f):
            os.remove(f)
        for k, v in list(self.index['aliases'].items()):
            if v == other_id:
                self.index['aliases'][k] = keep_id
        self.index['aliases'][other_id] = keep_id
        self._save_index()

    def find_by_name(self, name):
        """Первый (раньше созданный) атлет с таким именем, без учёта
        регистра. Порядок index.yaml = порядок создания."""
        key = str(name).strip().casefold()
        for k, a in self.index['athletes'].items():
            if str(a.get('name', '')).strip().casefold() == key:
                return k
        return None

    def set_me(self, athlete_id):
        """Отмечает «это я» (один атлет); None - снять отметку."""
        if athlete_id is not None:
            self._athlete(athlete_id)
        for k, a in self.index['athletes'].items():
            a['is_me'] = (k == athlete_id)
        self._save_index()

    def me(self):
        for k, a in self.index['athletes'].items():
            if a.get('is_me'):
                return k
        return None

    def link(self, local_id, bank_id, bank_athlete_id):
        """Связь «локальный атлет = атлет банка» (образцы банка добавляются
        к локальному при сопоставлении, сам атлет банка отдельно не идёт)."""
        a = self._athlete(local_id)
        ref = {'bank': bank_id, 'id': bank_athlete_id}
        if ref not in a['same_as']:
            a['same_as'].append(ref)
            self._save_index()

    def unlink(self, local_id, bank_id, bank_athlete_id):
        a = self._athlete(local_id)
        ref = {'bank': bank_id, 'id': bank_athlete_id}
        if ref in a['same_as']:
            a['same_as'].remove(ref)
            self._save_index()

    # === Образцы ===

    def _samples_file(self, athlete_id):
        return os.path.join(self.root, f'{athlete_id}.npz')

    def _load_samples(self, athlete_id):
        f = self._samples_file(athlete_id)
        if not os.path.exists(f):
            return {'vest': np.zeros((0, VEST_DIM)), 'boat': np.zeros((0, BOAT_DIM)),
                    'quality': np.zeros(0), 'feature_version': np.array([], dtype=str),
                    'created': np.array([], dtype=str), 'source': np.array([], dtype=str)}
        with np.load(f, allow_pickle=False) as d:
            s = {k: d[k] for k in ('vest', 'boat', 'quality',
                                    'feature_version', 'created')}
            # файлы до появления source - образцы без источника
            s['source'] = d['source'] if 'source' in d.files \
                else np.array([''] * len(s['quality']))
            return s

    def _save_samples(self, athlete_id, s):
        _atomic_write(self._samples_file(athlete_id),
                      lambda fh: np.savez(fh, **s))

    def add_sample(self, athlete_id, vest, boat, quality=1.0, source=''):
        """Добавляет образец (source - откуда он, для remove_samples).
        False - образец пустой (нет OSNet-части) и не сохранён. Хранится не более MAX_SAMPLES лучших по quality
        (при равенстве - свежие)."""
        a = self._athlete(athlete_id)
        vest = np.asarray(vest, dtype=float).reshape(-1)
        boat = np.zeros(BOAT_DIM) if boat is None else np.asarray(boat, dtype=float).reshape(-1)
        if vest.shape != (VEST_DIM,) or boat.shape != (BOAT_DIM,):
            raise ValueError(f'sample shape vest={vest.shape} boat={boat.shape}, '
                             f'expected ({VEST_DIM},) and ({BOAT_DIM},)')
        if float(np.linalg.norm(vest[HSV_DIM:])) < 1e-6:
            return False
        s = self._load_samples(athlete_id)
        now = _now()
        s = {'vest': np.vstack([s['vest'], vest]),
             'boat': np.vstack([s['boat'], boat]),
             'quality': np.append(s['quality'], float(quality)),
             'feature_version': np.append(s['feature_version'], FEATURE_VERSION),
             'created': np.append(s['created'], now),
             'source': np.append(s['source'], str(source or ''))}
        n = len(s['quality'])
        if n > MAX_SAMPLES:
            # по quality убыв., при равенстве - более поздний индекс (свежее)
            order = sorted(range(n), key=lambda i: (-s['quality'][i], -i))
            keep = sorted(order[:MAX_SAMPLES])
            s = {k: v[keep] for k, v in s.items()}
        self._save_samples(athlete_id, s)
        a['last_seen'] = now
        self._save_index()
        return True

    def remove_samples(self, athlete_id, sources):
        """Удаляет образцы атлета с source из sources. -> сколько удалено."""
        self._athlete(athlete_id)
        sources = {str(x) for x in sources if x}
        s = self._load_samples(athlete_id)
        keep = [i for i, src in enumerate(s['source']) if str(src) not in sources]
        removed = len(s['quality']) - len(keep)
        if removed:
            self._save_samples(athlete_id, {k: v[keep] for k, v in s.items()})
            self._matching_cache = None
        return removed

    def sample_count(self, athlete_id):
        """Всего образцов атлета (любой версии признаков)."""
        self._athlete(athlete_id)
        return len(self._load_samples(athlete_id)['quality'])

    def samples(self, athlete_id):
        """Образцы совместимой версии признаков:
        {'vest': (N, 1664), 'boat': (N, 18), 'quality': (N,)}."""
        self._athlete(athlete_id)
        s = self._load_samples(athlete_id)
        ok = s['feature_version'] == FEATURE_VERSION
        return {'vest': s['vest'][ok], 'boat': s['boat'][ok],
                'quality': s['quality'][ok]}

    # === Банки ===

    def exports(self):
        """Выпущенные этой библиотекой банки (копии записей), свежие первыми."""
        return [dict(e) for e in reversed(self.index['exports'])]

    def _export_rows(self, ids):
        """Атлеты для экспорта: локальный uuid или '<bank_id>:<id>' атлета
        подключённого банка (переслать чужого дальше; его источник
        сохраняется). -> [(запись meta, vest, boat, quality, fv, origin)]."""
        rows = []
        for key in ids:
            key = str(key)
            if ':' in key and key not in self.index['athletes']:
                bank_id, bid = key.split(':', 1)
                e = self._bank_entry(bank_id)
                b = self._load_bank(e) if e else None
                ma = None
                for i, x in enumerate((b or {}).get('meta', {}).get('athletes', [])):
                    if str(x.get('id')) == bid:
                        ma = (i, x)
                if ma is None:
                    raise UnknownAthleteError(key)
                sel = b['athlete'] == ma[0]
                rec = {'id': bid, 'name': ma[1].get('name'),
                       'consent': ma[1].get('consent'),
                       'same_as': list(ma[1].get('same_as') or [])}
                rows.append((rec, b['vest'][sel], b['boat'][sel], b['quality'][sel],
                             b['feature_version'][sel], b['origin'][sel]))
                continue
            a = self._athlete(key)
            s = self._load_samples(key)
            ok = s['feature_version'] == FEATURE_VERSION
            rec = {'id': key, 'name': a['name'], 'consent': a.get('consent'),
                   'same_as': [dict(r) for r in a['same_as']]}
            n = int(ok.sum())
            rows.append((rec, s['vest'][ok], s['boat'][ok], s['quality'][ok],
                         s['feature_version'][ok],
                         np.array([self.library_id] * n, dtype=str)))
        return rows

    def export_bank(self, ids, path, name, author, version=None, bank_id=None,
                    kind='bank'):
        """Экспорт атлетов ids (uuid или '<bank_id>:<id>') в один .npz банка.
        bank_id - выпустить новую версию уже розданного банка (version по
        умолчанию - прошлая +1), иначе новый uuid и версия 1. kind
        'profile' - «Мой профиль» (один атлет). Выпуск запоминается в
        index.yaml['exports']. -> bank_id."""
        if kind not in BANK_KINDS:
            raise ValueError(f'bank kind {kind!r}')
        if kind == 'profile' and len(ids) != 1:
            raise ValueError('profile bank holds exactly one athlete')
        prev = [e for e in self.index['exports'] if e.get('bank_id') == bank_id] \
            if bank_id else []
        if version is None:
            version = (max(_version_key(e.get('version', 0))[0] for e in prev) + 1
                       if prev else 1)
        bank_id = bank_id or str(uuid.uuid4())
        athletes, cols = [], {k: [] for k in ('vest', 'boat', 'quality', 'athlete',
                                               'feature_version', 'origin')}
        for i, (rec, v, b, q, fv, org) in enumerate(self._export_rows(ids)):
            athletes.append(rec)
            cols['vest'] += list(v)
            cols['boat'] += list(b)
            cols['quality'] += list(q)
            cols['feature_version'] += [str(x) for x in fv]
            cols['origin'] += [str(x) for x in org]
            cols['athlete'] += [i] * len(q)
        meta = {'schema': BANK_SCHEMA, 'bank_id': bank_id, 'name': name,
                'author': author, 'version': version, 'kind': kind,
                'feature_version': FEATURE_VERSION,
                'profile_version': PROFILE_VERSION,
                'created': _now(), 'athletes': athletes}
        arrays = {
            'meta': np.array(json.dumps(meta, ensure_ascii=False)),
            'vest': np.array(cols['vest'], dtype=float).reshape(-1, VEST_DIM),
            'boat': np.array(cols['boat'], dtype=float).reshape(-1, BOAT_DIM),
            'quality': np.array(cols['quality'], dtype=float),
            'athlete': np.array(cols['athlete'], dtype=np.int32),
            'feature_version': np.array(cols['feature_version'], dtype=str),
            'origin': np.array(cols['origin'], dtype=str)}
        _atomic_write(path, lambda fh: np.savez(fh, **arrays))
        self.index['exports'].append({
            'bank_id': bank_id, 'name': name, 'author': author, 'version': version,
            'kind': kind, 'ids': [str(x) for x in ids], 'date': meta['created']})
        self._save_index()
        return bank_id

    @staticmethod
    def read_bank(path):
        """Читает и проверяет файл банка -> {'meta', 'vest', 'boat',
        'quality', 'athlete', 'feature_version', 'origin'}. Банк schema 1
        (без версии и источника у образцов) получает их из meta / bank_id.
        BankFormatError при любой несостыковке."""
        try:
            with np.load(path, allow_pickle=False) as d:
                meta = json.loads(str(d['meta']))
                b = {'meta': meta, 'vest': d['vest'], 'boat': d['boat'],
                     'quality': d['quality'], 'athlete': d['athlete']}
                for k in ('feature_version', 'origin'):
                    b[k] = d[k].astype(str) if k in d.files else None
        except Exception as e:
            raise BankFormatError(f'{path}: {e}') from e
        if not isinstance(meta, dict) or not meta.get('bank_id') \
                or not isinstance(meta.get('athletes') or [], list) \
                or any(not isinstance(a, dict) or not a.get('id')
                       for a in meta.get('athletes') or []):
            raise BankFormatError(f'{path}: bad bank meta')
        meta['bank_id'] = str(meta['bank_id'])
        meta['athletes'] = meta.get('athletes') or []
        meta.setdefault('kind', 'bank')
        n = len(b['athlete'])
        if b['feature_version'] is None:
            b['feature_version'] = np.array([str(meta.get('feature_version') or '')] * n,
                                            dtype=str)
        if b['origin'] is None:
            b['origin'] = np.array([meta['bank_id']] * n, dtype=str)
        na = len(meta['athletes'])
        if (b['vest'].shape != (n, VEST_DIM) or b['boat'].shape != (n, BOAT_DIM)
                or b['quality'].shape != (n,) or b['feature_version'].shape != (n,)
                or b['origin'].shape != (n,)
                or (n and (b['athlete'].min() < 0 or b['athlete'].max() >= na))):
            raise BankFormatError(f'{path}: inconsistent bank arrays')
        return b

    @staticmethod
    def bank_summary(bank):
        """Сводка банка для окна импорта: {name, author, version, kind,
        athletes, samples, compatible (образцов текущей версии модели),
        with_consent}."""
        meta = bank['meta']
        return {'name': meta.get('name') or '', 'author': meta.get('author') or '',
                'version': meta.get('version'), 'kind': meta.get('kind', 'bank'),
                'athletes': len(meta['athletes']), 'samples': len(bank['athlete']),
                'compatible': int((bank['feature_version'] == FEATURE_VERSION).sum()),
                'with_consent': sum(1 for a in meta['athletes'] if a.get('consent'))}

    def banks(self):
        """Подключённые банки (копии записей index.yaml) по priority."""
        return [dict(b) for b in sorted(self.index['banks'],
                                        key=lambda b: b.get('priority', 0))]

    def _bank_entry(self, bank_id):
        for b in self.index['banks']:
            if b['id'] == bank_id:
                return b
        return None

    def import_bank(self, path):
        """Подключает банк (копия в athletes/banks/). Тот же bank_id уже
        подключён - заменяется целиком, если версия новее, иначе
        BankVersionError. -> bank_id."""
        b = self.read_bank(path)
        meta = b['meta']
        bank_id = str(meta['bank_id'])
        old = self._bank_entry(bank_id)
        if old is not None and _version_key(meta.get('version', 0)) <= \
                _version_key(old.get('version', 0)):
            raise BankVersionError(bank_id, old.get('version'), meta.get('version'))
        rel = os.path.join('banks', f'{bank_id}.npz')
        dst = os.path.join(self.root, rel)

        def copy(fh):
            with open(path, 'rb') as src:
                shutil.copyfileobj(src, fh)
        _atomic_write(dst, copy)
        entry = {'id': bank_id, 'name': meta.get('name'),
                 'author': meta.get('author'), 'version': meta.get('version'),
                 'feature_version': meta.get('feature_version'),
                 'kind': meta.get('kind', 'bank'),
                 'path': rel.replace(os.sep, '/')}
        if old is not None:
            entry['priority'] = old.get('priority', 0)
            old.clear()
            old.update(entry)
        else:
            entry['priority'] = 1 + max((x.get('priority', 0)
                                         for x in self.index['banks']), default=0)
            self.index['banks'].append(entry)
        self._bank_cache.pop(bank_id, None)
        self._save_index()
        return bank_id

    def remove_bank(self, bank_id):
        """Отключает банк и удаляет его копию. Связи same_as на атлетов
        банка остаются (банк можно подключить снова)."""
        e = self._bank_entry(bank_id)
        if e is None:
            return False
        self.index['banks'].remove(e)
        f = os.path.join(self.root, e['path'])
        if os.path.exists(f):
            os.remove(f)
        self._bank_cache.pop(bank_id, None)
        self._save_index()
        return True

    def set_bank_priority(self, bank_id, priority):
        e = self._bank_entry(bank_id)
        if e is None:
            raise LibraryError(f'unknown bank: {bank_id}')
        e['priority'] = priority
        self._save_index()

    def move_bank(self, bank_id, delta):
        """Сдвигает банк в порядке сравнения на delta (-1 - выше).
        Приоритеты перенумеровываются 1..N. -> новая позиция или None."""
        order = [b['id'] for b in self.banks()]
        if bank_id not in order:
            return None
        i = order.index(bank_id)
        j = max(0, min(len(order) - 1, i + delta))
        order.insert(j, order.pop(i))
        for pos, bid in enumerate(order, start=1):
            self._bank_entry(bid)['priority'] = pos
        self._save_index()
        return j

    def _load_bank(self, entry):
        bid = entry['id']
        if bid not in self._bank_cache:
            try:
                self._bank_cache[bid] = self.read_bank(
                    os.path.join(self.root, entry['path']))
            except BankFormatError:
                self._bank_cache[bid] = None
        return self._bank_cache[bid]

    @staticmethod
    def _bank_athlete_samples(bank):
        """{athlete_id: (name, [vest], [boat], [same_as id])} - образцы
        текущей версии модели (остальные пропускаются)."""
        meta = bank['meta']
        ok = bank['feature_version'] == FEATURE_VERSION
        out = {}
        for i, a in enumerate(meta['athletes']):
            sel = (bank['athlete'] == i) & ok
            refs = [str(r.get('id')) for r in a.get('same_as') or []
                    if isinstance(r, dict) and r.get('id')]
            out[str(a['id'])] = (a.get('name'), list(bank['vest'][sel]),
                                 list(bank['boat'][sel]), refs)
        return out

    def bank_athletes(self, bank_id):
        """Атлеты подключённого банка для окна: [{id, key ('<bank>:<id>'),
        name, samples (текущей версии), consent, linked (uuid локального
        атлета со связью same_as или с тем же id) }]. [] - банк не
        читается."""
        e = self._bank_entry(bank_id)
        b = self._load_bank(e) if e else None
        if b is None:
            return []
        links = {}
        for aid, a in self.index['athletes'].items():
            for ref in a['same_as']:
                if ref.get('bank') == bank_id:
                    links.setdefault(str(ref.get('id')), aid)
        out = []
        for bid, (name, vests, _, _) in self._bank_athlete_samples(b).items():
            consent = next((a.get('consent') for a in b['meta']['athletes']
                            if str(a['id']) == bid), None)
            linked = links.get(bid) or (bid if bid in self.index['athletes'] else None)
            out.append({'id': bid, 'key': f'{bank_id}:{bid}', 'name': name or '',
                        'samples': len(vests), 'consent': consent, 'linked': linked})
        return out

    # === Сопоставление ===

    def matching_banks(self):
        """Банки для сравнения (athlete_groups._group_scores):
        {key: {'name', 'vest': [норм. векторы], 'boat': [...], 'source'}}.
        key - uuid локального атлета или '<bank_id>:<athlete_id>'.
        Приоритет: личная библиотека > банки по priority (меньше - выше):
        атлет банка, уже связанный same_as с локальным или встречающийся
        в банке выше по приоритету (или совпадающий по id с локальным,
        или связанный у автора банка same_as с уже взятым), отдельно не
        добавляется. Подписи дня (athletes.yaml) - выше всего этого, их
        учитывают лента и плитки."""
        if self._matching_cache is not None:
            return self._matching_cache
        banks = [(e, self._load_bank(e)) for e in self.banks()]
        bank_samples = {e['id']: self._bank_athlete_samples(b)
                        for e, b in banks if b is not None}
        out = {}
        taken = set(self.index['athletes'])     # id атлетов, уже представленных
        for aid, a in self.index['athletes'].items():
            s = self.samples(aid)
            vests, boats = list(s['vest']), list(s['boat'])
            for ref in a['same_as']:
                linked = bank_samples.get(ref.get('bank'), {}).get(ref.get('id'))
                taken.add(str(ref.get('id')))
                if linked:
                    vests += linked[1]
                    boats += linked[2]
            if not vests:
                continue
            out[aid] = dict(_norm_samples(vests, boats), name=a['name'],
                            source=LOCAL_SOURCE)
        for e, _ in banks:
            for bid, (name, vests, boats, refs) in bank_samples.get(e['id'], {}).items():
                # тот же человек уже выше: тот же id или связь same_as автора
                if bid in taken or taken.intersection(refs) or not vests:
                    continue
                taken.add(bid)
                taken.update(refs)
                out[f"{e['id']}:{bid}"] = dict(_norm_samples(vests, boats),
                                               name=name, source=e['id'])
        self._matching_cache = out
        return out

    # === Миграция 1.x ===

    def migrate_registry(self, old_npz_path):
        """Однократный перенос athlete_registry.npz (имя -> атлет).
        Старый файл не трогается. -> число перенесённых образцов
        (0, если перенос уже был или файла нет)."""
        if 'registry' in self.index['migrations'] or not os.path.exists(old_npz_path):
            return 0
        with np.load(old_npz_path, allow_pickle=True) as d:
            names, vests, boats = list(d['names']), d['vest'], d['boat']
        count = 0
        for i, name in enumerate(names):
            name = str(name)
            aid = self.find_by_name(name) or self.create(name)
            if self.add_sample(aid, vests[i], boats[i]):
                count += 1
        self.index['migrations']['registry'] = {
            'path': os.path.abspath(old_npz_path), 'date': _now(), 'samples': count}
        self._save_index()
        return count
