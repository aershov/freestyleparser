"""Атлеты на плитках нарезанных попыток дня (линия 2.x).

При «Узнавать атлетов» (processing.yaml athletes_enabled):
- ярлык атлета на плитке (athletes.yaml дня): подтверждённое имя,
  подсказка auto (имя), hint («Имя?»), нет («+»); клик - меню имён,
  выбор = подтверждение + образец в библиотеку; при нескольких
  отмеченных плитках имя назначается всем отмеченным;
- фильтры над сеткой: Все · Без атлета · На проверку (по группам,
  athletes_review.py) · <Имя>;
- «Определить атлетов»: профили клипов по треку + подсказки;
- «Атлеты…» - окно библиотеки (athletes_window.py);
- при открытии дня - однократный перенос mapping.yaml/assignments.yaml.

Логика без UI - tiles_model.py / ribbon_model.py. Методы приложения -
в AthletesTilesMixin (FreestyleParserApp наследует).
"""

import logging
import os
import time
import tkinter as tk
import traceback
from tkinter import messagebox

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
        self._review_chip(bar, counts[tm.F_REVIEW], cur == (tm.F_REVIEW,))
        for aid, n in sorted(counts['athletes'].items(),
                             key=lambda kv: (-kv[1], self._athlete_name(kv[0]).casefold())):
            chip(f"{self._athlete_name(aid)} ({n})", (tm.F_ATHLETE, aid))
        btn = tk.Button(bar, text=i18n.tr("Атлеты…"), command=self.open_athletes_window)
        btn.pack(side=tk.RIGHT, padx=2)
        groups = tk.Button(bar, text=i18n.tr("Группы дня"),
                           command=lambda: self.open_clips_view('all'))
        groups.pack(side=tk.RIGHT, padx=2)
        self._attach_tooltip(groups, i18n.tr(
            "Нарезанные попытки, сгруппированные по похожести атлета:\n"
            "назвать группу целиком одним кликом."))
        try:
            new = len(rm.new_people_cards(self._clip_cards(day)))
        except Exception:
            new = 0
        if new:
            link = tk.Label(bar, text=i18n.tr("Новых людей: {n} групп — назовите их", n=new),
                            fg='#e65100', cursor='hand2', font=('Arial', 10, 'underline'))
            link.pack(side=tk.RIGHT, padx=6)
            link.bind('<Button-1>', lambda e: self.open_clips_view('new'))
        det = tk.Button(bar, text=i18n.tr("Определить атлетов"),
                        command=self.start_detect_athletes)
        det.pack(side=tk.RIGHT, padx=2)
        self._attach_tooltip(det, i18n.tr(
            "Для нарезанных попыток дня: запомнить внешность атлета\n"
            "каждого клипа и подписать попытки по библиотеке атлетов.\n"
            "Подтверждённые подписи не меняются."))

    def _set_athletes_filter(self, flt):
        self._athletes_filter = flt
        self._clips_view = None   # из «Групп дня» / «На проверку» - к сетке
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
        warn = self.clip_warning(attempt) if label == tm.LABEL_CONFIRMED else None
        if warn:
            text = f"⚠ {text}"
        lbl = tk.Label(frame, text=text, fg=fg, font=font, cursor='hand2')
        lbl.pack(fill=tk.X)
        lbl.bind('<Button-1>', lambda e, a=attempt: self._tile_menu(e, a))
        tip = self._tile_tooltip(attempt, label, store)
        self._attach_tooltip(lbl, f"⚠ {warn}\n\n{tip}" if warn else tip)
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
            checked = self._mix_check(targets, key, name, store, 'clips')
            if checked is None:
                return
            targets, exclude = checked
            if not targets:
                return
            with self._day_lock():
                day = da.load_day(self.output_folder)
                # прежние подтверждения этих попыток и их образцы - снимаются
                rm.reset(day, [t for t in targets
                               if (day['attempts'].get(t) or {}).get('status') == tm.CONFIRMED],
                         lib, tag)
                aid, created = rm.resolve_athlete(lib, key, name)
                added = rm.confirm(lib, day, tag, targets, store, aid, created,
                                   exclude=exclude)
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

    # === «Определить атлетов» ===

    def start_detect_athletes(self):
        if self.processing:
            messagebox.showinfo(i18n.tr("Информация"),
                                i18n.tr("Идёт обработка - дождитесь завершения."))
            return
        self.processing = True
        self._progress_percent = 0.0
        self._lock_run_buttons()
        self._start_worker(self._detect_athletes_worker)

    def _detect_athletes_worker(self):
        """Профили клипов без track/v1 (по треку, ROI дня) -> образцы из
        подтверждённых -> подсказки auto/hint остальным."""
        import track_profile
        t0 = time.time()
        try:
            folder = self.output_folder
            day = self._load_day_athletes()
            store = self._load_profile_store()
            clips = sorted(f for f in os.listdir(folder) if f.endswith('.mp4'))
            # подписи дня на клипы, которых нет на диске
            for n in sorted(set(day['attempts']) - set(clips)):
                if not rm.is_cand_key(n):
                    self.log(i18n.tr("  {name}: клипа нет на диске - пропущен", name=n))
            todo = tm.needs_profile(store, clips, track_profile.PROFILE_VERSION)
            colour = tm.needs_boat2(store, clips, track_profile.PROFILE_VERSION)
            self.log(i18n.tr("Определить атлетов: клипов {n}, считать профиль: {k}",
                             n=len(clips), k=len(todo)))
            if colour:
                self.log(i18n.tr("  досчитать цвет лодки (профиль старый): {n}",
                                 n=len(colour)))
            model = embedder = None
            if todo or colour:
                import attempts_v2
                model = attempts_v2._get_model()
                embedder = attempts_v2._get_embedder(attempts_v2.default_device())
            for i, name in enumerate(todo):
                if not self.processing:
                    self.log(i18n.tr("Определение атлетов остановлено: {done} из {total}",
                                     done=i, total=len(todo)), logging.WARNING)
                    break
                self._progress_percent = 90.0 * i / max(1, len(todo))
                path = os.path.join(folder, name)
                if not os.path.exists(path):
                    self.log(i18n.tr("  {name}: клипа нет на диске - пропущен", name=name))
                    continue
                prof = track_profile.profile_from_clip_track(path, self.roi, model, embedder)
                if prof is None:
                    self.log(i18n.tr("  {name}: атлет в клипе не найден", name=name))
                    continue
                store[name] = {'vest': prof['vest'], 'boat': prof['boat'],
                               'version': prof['profile_version']}
                if prof.get('boat2') is not None:
                    store[name]['boat2'] = prof['boat2']
                if i % 10 == 9 or i == len(todo) - 1:
                    self._save_profile_store(store)
            self._save_profile_store(store)
            if self.processing:
                self._backfill_boat2(store, colour, model)
            lib = self._ribbon_library()
            tag = self._ribbon_day_tag()
            with self._day_lock():
                import day_athletes as da
                day = da.load_day(folder)
                tm.canonicalize_day(day, lib.canonical)
                seeded = tm.seed_samples(lib, day, tag, store, clips,
                                         track_profile.PROFILE_VERSION, lib.canonical)
                counts = tm.apply_suggestions(day, store, lib.matching_banks(), clips,
                                              lib.canonical)
                da.save_day(folder, day)
            self._progress_percent = 100.0
            self.log(i18n.tr("Атлеты определены за {sec:.0f}с: подтверждено {c}, "
                             "подсказок {a} + «?» {h}, без атлета {none}; образцов "
                             "из подтверждённых: {s}", sec=time.time() - t0,
                             c=counts['confirmed'], a=counts['auto'], h=counts['hint'],
                             none=counts['none'], s=seeded))
            if counts['new_groups']:
                self.log(i18n.tr("Новых людей: {n} групп без подтверждённых попыток и "
                                 "без похожих в библиотеке - назовите их (меню на плитке)",
                                 n=counts['new_groups']))
        except Exception as e:
            self.log(i18n.tr("Ошибка определения атлетов: {err} {trace}", err=e,
                             trace=traceback.format_exc()), logging.ERROR)
        finally:
            self.processing = False
            self.need_update_attempts = True
            self.post_ui(lambda: self._after_worker_ui(False))

    def _backfill_boat2(self, store, names, model):
        """Цвет лодки «без воды» для клипов со старым профилем (vest/boat
        не меняются, образцы библиотеки тоже) - правило цвета в «Группах
        дня» начинает работать и на уже обработанных днях."""
        import track_profile
        for i, name in enumerate(names):
            if not self.processing:
                self.log(i18n.tr("Цвет лодки: остановлено, {done} из {total}",
                                 done=i, total=len(names)), logging.WARNING)
                break
            self._progress_percent = 90.0 * i / max(1, len(names))
            b = track_profile.boat2_from_video(os.path.join(self.output_folder, name),
                                               self.roi, model)
            if b is not None:
                store[name]['boat2'] = b
            if i % 20 == 19:
                self._save_profile_store(store)
        if names:
            self._save_profile_store(store)

    # === Окно «Атлеты…» ===

    def open_athletes_window(self):
        from athletes_window import AthletesWindow
        AthletesWindow(self)

    # === Профили попыток и чистка подписей ===

    def _load_profile_store(self):
        return self.attribution.load_profile_store()

    def _save_profile_store(self, store):
        self.attribution.save_profile_store(store)

    def _prune_day_athletes(self, names=None):
        """Убирает подписи атлетов дня на клипы names (None - на все
        клипы, которых нет на диске). Разметки скана не трогаются."""
        import day_athletes as da
        folder = getattr(self, 'output_folder', None)
        if not folder or not os.path.exists(da.day_file(folder)):
            return 0
        with self._day_lock():
            day = da.load_day(folder)
            if names is None:
                names = [n for n in day['attempts'] if not rm.is_cand_key(n)
                         and not os.path.exists(os.path.join(folder, n))]
            gone = [n for n in names if n in day['attempts']]
            for n in gone:
                del day['attempts'][n]
            if gone:
                da.save_day(folder, day)
        return len(gone)
