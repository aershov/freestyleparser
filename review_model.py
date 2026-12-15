"""Очередь «На проверку» по группам дня (линия 2.x), без tkinter и строк UI.

Спорные попытки нарезанного дня разбираются не по одной, а группами
(группы дня - ribbon_model.clip_cards, порог 0.89 с цветом лодки):
- подсказки движка (athletes.yaml status suggested: «Имя?» и auto) -
  группа дня x подсказанный атлет = одна группа проверки;
- выбросы подтверждённой группы («⚠ похоже, тут двое») - одна группа
  проверки на атлета; «Это он» запоминается в athletes.yaml
  (OUTLIERS_OK), и выброс больше не показывается;
- подсказки на клипы вне групп (нет профиля текущей версии, например
  перенесённые из assignments.yaml) - по подсказанному атлету.
Порядок: подсказки по убыванию размера группы, затем выбросы.

То же для ненарезанных разметок скана (лента «Атлеты дня»,
ribbon_model.build_cards): там подсказки живут в карточках, а не в
athletes.yaml, - группой проверки становится карточка с именем auto/hint
(card_queue). У группы src: 'clips' | 'cands'.

«Отделить» попытку - ключ в athletes.yaml separate: подсказка снимается,
в группы дня попытка больше не сливается (tiles_model.apply_suggestions
и ribbon_model.clip_cards её пропускают).
"""

import day_athletes as da

KIND_SUGGESTED = 'suggested'
KIND_OUTLIERS = 'outliers'
OUTLIERS_OK = 'outliers_ok'     # ключ athletes.yaml: выбросы, признанные «это он»
SEPARATE = 'separate'           # ключ athletes.yaml: попытки вне групп

CONFIRMED = da.CONFIRMED
SUGGESTED = da.SUGGESTED


def _entry(day_attempts, key, canonical):
    a = (day_attempts or {}).get(key)
    if not a or not a.get('athlete'):
        return None
    aid = canonical(a['athlete']) if canonical else a['athlete']
    return None if aid is None else dict(a, athlete=aid)


def review_queue(cards, day_attempts, clips=None, canonical=None, outliers_ok=()):
    """Группы проверки.

    cards - карточки групп клипов (ribbon_model.clip_cards, с
    card_outliers); day_attempts - athletes.yaml['attempts']; clips -
    все клипы дня (для подсказок вне карточек; None - только карточки);
    outliers_ok - выбросы, уже признанные «это он».
    -> [{'id', 'kind', 'members', 'athlete', 'level' ('auto'|'hint'|
    'confirmed'), 'card_id', 'score'}]."""
    ok = set(outliers_ok or ())
    suggested, outl = [], []
    covered = set()
    for c in cards:
        covered.update(c['members'])
        if c['level'] == CONFIRMED:
            keys = [k for k in (c.get('outliers') or {}) if k not in ok]
            if keys:
                outl.append(_outlier_group(c, keys, 'clips'))
            continue
        by_athlete = {}
        for m in c['members']:
            a = _entry(day_attempts, m, canonical)
            if a is not None and a.get('status') == SUGGESTED:
                by_athlete.setdefault(a['athlete'], []).append((m, a))
        for aid, items in by_athlete.items():
            suggested.append(_suggested_group(f"{c['id']}|{aid}", aid, items, c['id']))
    rest = {}
    for m in clips or ():
        if m in covered:
            continue
        a = _entry(day_attempts, m, canonical)
        if a is not None and a.get('status') == SUGGESTED:
            rest.setdefault(a['athlete'], []).append((m, a))
    for aid, items in rest.items():
        suggested.append(_suggested_group(f"rest|{aid}", aid, items, None))
    return merge_queues(suggested, outl)


def card_queue(cards, outliers_ok=(), src='cands'):
    """Группы проверки из карточек ленты разметок: карточка с именем
    auto/hint - подтвердить/другой человек; подтверждённая с выбросами -
    выбросы. -> как review_queue."""
    ok = set(outliers_ok or ())
    out = []
    for c in cards:
        if c['level'] == CONFIRMED:
            keys = [k for k in (c.get('outliers') or {}) if k not in ok]
            if keys:
                out.append(_outlier_group(c, keys, src))
        elif c.get('athlete') and c['level'] in ('auto', 'hint'):
            out.append({'id': f"{src}:{c['id']}", 'kind': KIND_SUGGESTED,
                        'members': list(c['members']), 'athlete': c['athlete'],
                        'level': c['level'], 'card_id': c['id'], 'score': c.get('score'),
                        'src': src})
    return merge_queues(out)


def merge_queues(*queues):
    """Одна очередь: подсказки по убыванию размера, затем выбросы."""
    groups = [g for q in queues for g in q]
    return sorted(groups, key=lambda g: (g['kind'] == KIND_OUTLIERS,
                                         -len(g['members']), g['members'][0]))


def _outlier_group(c, keys, src):
    return {'id': f"{src}:{c['id']}|out", 'kind': KIND_OUTLIERS, 'members': keys,
            'athlete': c.get('athlete'), 'level': CONFIRMED, 'card_id': c['id'],
            'score': None, 'src': src}


def _suggested_group(gid, aid, items, card_id):
    hint = any(a.get('level') == 'hint' for _m, a in items)
    sims = [a['sim'] for _m, a in items if a.get('sim') is not None]
    return {'id': gid, 'kind': KIND_SUGGESTED, 'members': [m for m, _a in items],
            'athlete': aid, 'level': 'hint' if hint else 'auto', 'card_id': card_id,
            'score': round(sum(sims) / len(sims), 4) if sims else None, 'src': 'clips'}


def queue_size(queue):
    """(групп, попыток) в очереди."""
    return len(queue), sum(len(g['members']) for g in queue)


def current_index(queue, cur_id, pos):
    """Какую группу показывать после пересчёта очереди: прежнюю по id,
    если она ещё есть, иначе - ту, что встала на её место (pos), с
    ограничением концом очереди. -> индекс или None (очередь пуста)."""
    if not queue:
        return None
    for i, g in enumerate(queue):
        if g['id'] == cur_id:
            return i
    return max(0, min(int(pos or 0), len(queue) - 1))


def mark_outliers_ok(day_data, keys):
    """«Это он» для выбросов подтверждённой группы."""
    lst = day_data.setdefault(OUTLIERS_OK, [])
    for k in keys:
        if k not in lst:
            lst.append(k)


def drop_ok_outliers(cards, outliers_ok):
    """Убирает признанные выбросы из card['outliers'] (⚠ на карточках и
    плитках больше не показывается)."""
    ok = set(outliers_ok or ())
    if not ok:
        return cards
    for c in cards:
        if c.get('outliers'):
            c['outliers'] = {k: v for k, v in c['outliers'].items() if k not in ok}
    return cards


def separate(day_data, keys):
    """«Отделить»: подсказки снимаются, попытки больше не сливаются в
    группы дня. Подтверждённые не трогаются (их снимает ribbon_model.reset
    вместе с образцами). -> отделённые ключи."""
    lst = day_data.setdefault(SEPARATE, [])
    for k in keys:
        a = day_data['attempts'].get(k)
        if a and a.get('status') == SUGGESTED:
            del day_data['attempts'][k]
        if k not in lst:
            lst.append(k)
    return list(keys)


def unseparate(day_data, keys):
    """Попытки снова участвуют в группах (подтверждены именем)."""
    lst = day_data.get(SEPARATE)
    if not lst:
        return
    keys = set(keys)
    lst[:] = [k for k in lst if k not in keys]
    if not lst:
        del day_data[SEPARATE]
