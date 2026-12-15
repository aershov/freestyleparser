"""Обмен профилями атлетов (линия 2.x): логика окна «Атлеты…» для
банков без tkinter - подсказки «это тот же человек» при импорте,
выпуск банка / «Мой профиль», строки списка банков.

Связь атлета банка с личным атлетом (same_as) только подтверждаемая:
подсказка по тому же имени или по похожести образцов, пользователь
снимает или ставит галочку. Образцы не смешиваются: связь добавляет
образцы банка к личному атлету только при сравнении.
"""

import re

import numpy as np

import athlete_groups as ag
import athlete_library as al

# похожесть образцов атлета банка на личного атлета: те же пороги, что
# у подписей групп (автоподпись 0.88 / отрыв 0.03)
LINK_THRESHOLD = ag.AUTO_THRESHOLD
LINK_MARGIN = ag.AUTO_MARGIN

SAME_ID, LINKED, SAME_NAME, SIMILAR = 'same_id', 'linked', 'name', 'similar'


def _score(bank_vests, bank_boats, lib_vests, lib_boats, w_boat=ag.W_BOAT):
    """Похожесть атлета банка на личного: среднее по образцам банка от
    максимума по образцам личного (как _group_scores)."""
    if not len(bank_vests) or not len(lib_vests):
        return 0.0
    S = ag._sim(ag._prep(bank_vests, bank_boats), ag._prep(lib_vests, lib_boats), w_boat)
    return float(S.max(axis=1).mean())


def suggest_links(library, bank):
    """Подсказки для окна импорта банка (результат read_bank):
    [{id, name, samples, local, reason, score}] в порядке банка.
    local - uuid личного атлета или None; reason: same_id (это и есть
    личный атлет - вернулся свой профиль), linked (связь уже есть),
    name (то же имя), similar (образцы похожи >= LINK_THRESHOLD с
    отрывом LINK_MARGIN), None - нет подсказки (появится как атлет
    банка)."""
    bank_id = bank['meta']['bank_id']
    athletes = library.athletes()
    links = {}
    for aid, a in athletes.items():
        for ref in a.get('same_as') or []:
            if ref.get('bank') == bank_id:
                links.setdefault(str(ref.get('id')), aid)
    local = {}
    for aid in athletes:
        s = library.samples(aid)
        if len(s['vest']):
            local[aid] = s
    out = []
    for bid, (name, vests, boats, _) in library._bank_athlete_samples(bank).items():
        row = {'id': bid, 'name': name or '', 'samples': len(vests),
               'local': None, 'reason': None, 'score': None}
        out.append(row)
        if bid in athletes:
            row.update(local=bid, reason=SAME_ID)
            continue
        if bid in links:
            row.update(local=links[bid], reason=LINKED)
            continue
        scores = sorted(((_score(vests, boats, s['vest'], s['boat']), aid)
                         for aid, s in local.items()), reverse=True)
        by_name = library.find_by_name(name) if name else None
        if by_name:
            sc = next((v for v, aid in scores if aid == by_name), None)
            row.update(local=by_name, reason=SAME_NAME,
                       score=None if sc is None else round(sc, 4))
            continue
        if scores:
            best, aid = scores[0]
            second = scores[1][0] if len(scores) > 1 else 0.0
            if best >= LINK_THRESHOLD and best - second >= LINK_MARGIN:
                row.update(local=aid, reason=SIMILAR, score=round(best, 4))
    return out


def apply_links(library, bank_id, choices):
    """Подтверждённые связи импорта: {id атлета банка: uuid личного или
    None}. Связь ставится link, снятая галочка у уже связанного - unlink.
    Свой же профиль (тот же id) связи не требует. -> (связано, отвязано)."""
    athletes = library.athletes()
    linked = unlinked = 0
    for bid, aid in choices.items():
        bid = str(bid)
        current = [x for x, a in athletes.items()
                   if {'bank': bank_id, 'id': bid} in (a.get('same_as') or [])]
        for x in current:
            if x != aid:
                library.unlink(x, bank_id, bid)
                unlinked += 1
        if aid and aid != bid and aid not in current and aid in athletes:
            library.link(aid, bank_id, bid)
            linked += 1
    return linked, unlinked


def bank_rows(library):
    """Строки списка банков (по порядку сравнения): [(bank_id, имя,
    автор, версия, атлетов, вид)]."""
    rows = []
    for e in library.banks():
        rows.append((e['id'], e.get('name') or '', e.get('author') or '',
                     '' if e.get('version') is None else str(e['version']),
                     len(library.bank_athletes(e['id'])), e.get('kind') or 'bank'))
    return rows


def export_choices(library):
    """Прошлые выпуски для «новой версии банка»: [(bank_id, имя, версия,
    следующая версия)], по одному на bank_id, свежие первыми; «Мой
    профиль» не входит (у него свой выпуск)."""
    seen, out = set(), []
    for e in library.exports():
        bid = e.get('bank_id')
        if bid in seen or e.get('kind') == 'profile':
            continue
        seen.add(bid)
        versions = [al._version_key(x.get('version', 0))[0] for x in library.exports()
                    if x.get('bank_id') == bid]
        out.append((bid, e.get('name') or '', e.get('version'), max(versions) + 1))
    return out


def profile_export_id(library, athlete_id):
    """bank_id прошлого «Моего профиля» этого атлета (новая версия того
    же профиля заменит старую у получателей) или None."""
    for e in library.exports():
        if e.get('kind') == 'profile' and e.get('ids') == [athlete_id]:
            return e.get('bank_id')
    return None


def safe_filename(name, default='bank'):
    """Имя файла банка из названия: без символов, запрещённых в путях."""
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', '_', str(name or '')).strip(' ._')
    return (s or default)[:80] + '.npz'


def bank_samples_ok(bank):
    """True - в банке есть образцы текущей версии модели."""
    return bool(np.any(bank['feature_version'] == al.FEATURE_VERSION))


def last_author(library):
    """Автор последнего выпуска (поле «Автор» по умолчанию) или ''."""
    for e in library.exports():
        if e.get('author'):
            return e['author']
    return ''
