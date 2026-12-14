"""Атлеты на плитках нарезанных попыток дня (линия 2.x).

При «Узнавать атлетов» (processing.yaml athletes_enabled):
- ярлык атлета на плитке (athletes.yaml дня): подтверждённое имя,
  подсказка auto (имя), hint («Имя?»), нет («+»); клик - меню имён,
  выбор = подтверждение + образец в библиотеку; при нескольких
  отмеченных плитках имя назначается всем отмеченным;
- фильтры над сеткой: Все · Без атлета · На проверку · <Имя>;
- при открытии дня - однократный перенос mapping.yaml/assignments.yaml.

Логика без UI - tiles_model.py / ribbon_model.py. Методы приложения -
в AthletesTilesMixin (FreestyleParserApp наследует).
"""

import logging
import os
import tkinter as tk

import i18n
import ribbon_model as rm
import tiles_model as tm


class AthletesTilesMixin:
    """Атлеты на плитках попыток (см. docstring модуля)."""

    # === Состояние дня ===

    def _athletes_on(self):
        return bool((getattr(self, 'processing_params', None) or {})
                    .get('athletes_enabled', 0.0))

    def _day_lock(self):
        # тот же замок, что у ленты: athletes.yaml пишут и лента, и плитки
        return self._ribbon_lock_obj()

    def _load_day_athletes(self):
        """athletes.yaml дня с привязками на актуальных атлетов (после
        объединения/«Забыть» в библиотеке файл дня поправляется)."""
        import day_athletes as da
        lib = self._ribbon_library()
        with self._day_lock():
            day = da.load_day(self.output_folder)
            if tm.canonicalize_day(day, lib.canonical) and \
                    os.path.exists(da.day_file(self.output_folder)):
                da.save_day(self.output_folder, day)
        return day

    def _athlete_name(self, key, banks=None):
        lib = self._ribbon_library()
        if key in lib.index['athletes']:
            return lib.name(key)
        b = (banks or {}).get(key)
        return b.get('name') if b else str(key)

    def _athletes_migrate_day(self):
        """Однократный перенос mapping.yaml/assignments.yaml дня в
        athletes.yaml (при открытии дня с «Узнавать атлетов»)."""
        if not self._athletes_on() or not getattr(self, 'output_folder', None) \
                or not os.path.isdir(self.output_folder):
            return
        import day_athletes as da
        try:
            with self._day_lock():
                n = da.migrate_day(self.output_folder, self._ribbon_library())
            if n:
                self.log(i18n.tr("Атлеты дня перенесены в новый формат: {n} привязок", n=n))
        except Exception as e:
            self.log(i18n.tr("Ошибка переноса атлетов дня: {err}", err=e), logging.WARNING)

    # === Фильтры над сеткой ===

    def _build_athletes_filter_bar(self):
        """Строка фильтров по атлетам под строкой действий (видна только
        при «Узнавать атлетов»)."""
        self.athletes_filter_frame = tk.Frame(self.frame_attempts)
        self._athletes_filter = (tm.F_ALL,)

    def _render_athletes_filter_bar(self, names, day):
        bar = getattr(self, 'athletes_filter_frame', None)
        if bar is None:
            return
        for w in bar.winfo_children():
            w.destroy()
        if not self._athletes_on():
            bar.pack_forget()
            return
        if not bar.winfo_ismapped():
            bar.pack(fill=tk.X, padx=5, pady=(0, 4), after=self.actions_frame)
        lib = self._ribbon_library()
        counts = tm.filter_counts(names, day['attempts'], lib.canonical)
        cur = self._athletes_filter
        if cur[0] == tm.F_ATHLETE and cur[1] not in counts['athletes']:
            cur = self._athletes_filter = (tm.F_ALL,)

        def chip(text, flt):
            active = cur == flt
            b = tk.Label(bar, text=text, padx=6, pady=1, cursor='hand2',
                         relief=tk.SUNKEN if active else tk.RAISED, bd=1,
                         bg='#cfe3ff' if active else None)
            b.pack(side=tk.LEFT, padx=2)
            b.bind('<Button-1>', lambda e, f=flt: self._set_athletes_filter(f))

        chip(i18n.tr("Все ({n})", n=counts[tm.F_ALL]), (tm.F_ALL,))
        chip(i18n.tr("Без атлета ({n})", n=counts[tm.F_NONE]), (tm.F_NONE,))
        chip(i18n.tr("На проверку ({n})", n=counts[tm.F_REVIEW]), (tm.F_REVIEW,))
        for aid, n in sorted(counts['athletes'].items(),
                             key=lambda kv: (-kv[1], self._athlete_name(kv[0]).casefold())):
            chip(f"{self._athlete_name(aid)} ({n})", (tm.F_ATHLETE, aid))

    def _set_athletes_filter(self, flt):
        self._athletes_filter = flt
        self.update_attempt_thumbnails()

    def _filter_by_athletes(self, files):
        """Фильтр сетки по атлетам (полные пути)."""
        if not self._athletes_on() or getattr(self, '_athletes_filter', (tm.F_ALL,))[0] == tm.F_ALL:
            return files
        day = self._load_day_athletes()
        by_name = {os.path.basename(f): f for f in files}
        keep = tm.filter_attempts(list(by_name), day['attempts'], self._athletes_filter,
                                  self._ribbon_library().canonical)
        return [by_name[n] for n in keep]

    # === Ярлык на плитке ===

    def _build_tile_athlete(self, frame, attempt, day, store):
        lib = self._ribbon_library()
        label, aid = tm.tile_label(day['attempts'], attempt, lib.canonical)
        if label == tm.LABEL_CONFIRMED:
            text, fg, font = self._athlete_name(aid), '#1b5e20', ('Arial', 10, 'bold')
        elif label == tm.LABEL_AUTO:
            text, fg, font = self._athlete_name(aid), '#000000', ('Arial', 10)
        elif label == tm.LABEL_HINT:
            text, fg, font = i18n.tr("{name}?", name=self._athlete_name(aid)), \
                '#888888', ('Arial', 10, 'italic')
        else:
            text, fg, font = "+", '#888888', ('Arial', 10)
        lbl = tk.Label(frame, text=text, fg=fg, font=font, cursor='hand2')
        lbl.pack(fill=tk.X)
        lbl.bind('<Button-1>', lambda e, a=attempt: self._tile_menu(e, a))
        self._attach_tooltip(lbl, self._tile_tooltip(attempt, label, store))
        return lbl

    def _tile_tooltip(self, attempt, label, store):
        lines = []
        if label == tm.LABEL_CONFIRMED:
            lines.append(i18n.tr("Подтверждено"))
        elif label in (tm.LABEL_AUTO, tm.LABEL_HINT):
            lines.append(i18n.tr("Подсказка - клик, чтобы подтвердить"))
        try:
            banks = self._ribbon_library().matching_banks()
            for key, s in tm.attempt_candidates(store.get(attempt), banks):
                lines.append(f"{self._athlete_name(key, banks)} — {s * 100:.0f}%")
        except Exception:
            pass
        lines.append(i18n.tr("Клик - выбрать имя"))
        return "\n".join(lines)

    def _tile_targets(self, attempt):
        sel = getattr(self, 'selected_attempts', set())
        if attempt in sel and len(sel) > 1:
            return sorted(sel)
        return [attempt]

    def _tile_menu(self, event, attempt):
        import athlete_groups as ag
        targets = self._tile_targets(attempt)
        lib = self._ribbon_library()
        banks = lib.matching_banks()
        store = self._load_profile_store()
        day = self._load_day_athletes()
        menu = tk.Menu(self.root, tearoff=0)
        if len(targets) > 1:
            menu.add_command(label=i18n.tr("Для отмеченных: {n}", n=len(targets)),
                             state=tk.DISABLED)
            menu.add_separator()
        shown = set()
        prof = {t: store[t] for t in targets if t in store}
        if prof:
            group = {'members': list(prof)}
            scores = ag._group_scores(group, prof, banks, ag.W_BOAT)
            for key, s in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:5]:
                shown.add(key)
                name = self._athlete_name(key, banks)
                menu.add_command(label=f"{name} — {s * 100:.0f}%",
                                 command=lambda k=key, n=name: self._tile_assign(targets, k, n))
            # «как у …»: ближайший подтверждённый атлет дня
            named = {}
            for n, a in day['attempts'].items():
                if a.get('status') == tm.CONFIRMED and n in store and n not in targets:
                    named.setdefault(a['athlete'], []).append(n)
            hint = ag.next_group_hint(named, group, {**store, **prof}) if named else None
            if hint and hint[0] not in shown:
                name = self._athlete_name(hint[0])
                menu.add_command(label=i18n.tr("Как у «{name}» — {pct:.0f}%",
                                               name=name, pct=hint[1] * 100),
                                 command=lambda k=hint[0], n=name: self._tile_assign(targets, k, n))
        everyone = sorted(((a.get('name') or '', k) for k, a in lib.athletes().items()),
                          key=lambda t: t[0].casefold())
        if everyone:
            sub = tk.Menu(menu, tearoff=0)
            for name, key in everyone:
                sub.add_command(label=name,
                                command=lambda k=key, n=name: self._tile_assign(targets, k, n))
            if menu.index('end') is not None:
                menu.add_separator()
            menu.add_cascade(label=i18n.tr("Все атлеты"), menu=sub)
        menu.add_command(label=i18n.tr("Новый атлет…"),
                         command=lambda: self._tile_new_athlete(targets))
        if any(t in day['attempts'] for t in targets):
            menu.add_separator()
            menu.add_command(label=i18n.tr("Убрать"), command=lambda: self._tile_remove(targets))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _tile_new_athlete(self, targets):
        from tkinter import simpledialog
        name = simpledialog.askstring(i18n.tr("Новый атлет"), i18n.tr("Имя атлета:"),
                                      parent=self.root)
        if name and name.strip():
            self._tile_assign(targets, None, name.strip())

    def _tile_assign(self, targets, key, name):
        """Подтверждение имени для попыток: атлет в библиотеке, образцы
        (source «день/клип»), confirmed в athletes.yaml дня."""
        import day_athletes as da
        try:
            lib = self._ribbon_library()
            store = self._load_profile_store()
            tag = self._ribbon_day_tag()
            with self._day_lock():
                day = da.load_day(self.output_folder)
                # прежние подтверждения этих попыток и их образцы - снимаются
                rm.reset(day, [t for t in targets
                               if (day['attempts'].get(t) or {}).get('status') == tm.CONFIRMED],
                         lib, tag)
                aid, created = rm.resolve_athlete(lib, key, name)
                added = rm.confirm(lib, day, tag, targets, store, aid, created)
                da.save_day(self.output_folder, day)
            self.log(i18n.tr("Атлет {name}: попыток {n}, образцов в библиотеку: {k}",
                             name=lib.name(aid), n=len(targets), k=added))
        except Exception as e:
            self.log(i18n.tr("Ошибка подписи атлета: {err}", err=e), logging.ERROR)
        self.need_update_attempts = True

    def _tile_remove(self, targets):
        import day_athletes as da
        try:
            with self._day_lock():
                day = da.load_day(self.output_folder)
                removed, forgotten = rm.reset(day, targets, self._ribbon_library(),
                                              self._ribbon_day_tag())
                da.save_day(self.output_folder, day)
            self.log(i18n.tr("Подпись снята: попыток {n}, образцов убрано: {k}",
                             n=len(targets), k=removed))
        except Exception as e:
            self.log(i18n.tr("Ошибка подписи атлета: {err}", err=e), logging.ERROR)
        self.need_update_attempts = True
