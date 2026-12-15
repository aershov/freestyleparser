"""Окно «Атлеты…» (линия 2.x).

Вкладка «Мои атлеты» - библиотека на этом компьютере: список (имя,
«это я», образцов, последний раз виден), переименовать, объединить двух,
«Забыть», «Это я», «Поделиться…» (банк из выбранных атлетов) и «Мой
профиль…» (файл со своим профилем, чтобы отдать тренеру/другу).

Вкладка «Банки» - подключённые файлы банков: импорт с подтверждением
«это тот же человек», порядок сравнения (выше - важнее), связать /
отвязать атлета банка с личным, удалить банк.

Логика - athlete_library / bank_model / tiles_model.
"""

import logging
import os
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import athlete_library as al
import bank_model as bm
import i18n
import tiles_model as tm

BANK_FILETYPES = [("FreestyleParser bank", "*.npz")]


def _reason_text(row):
    r = row['reason']
    if r == bm.SAME_ID:
        return i18n.tr("это ваш атлет")
    if r == bm.LINKED:
        return i18n.tr("уже связан")
    if r == bm.SAME_NAME:
        return i18n.tr("то же имя")
    if r == bm.SIMILAR:
        return i18n.tr("похож на {pct}%", pct=round((row['score'] or 0) * 100))
    return ""


class AthletesWindow:
    def __init__(self, app):
        self.app = app
        self.lib = app._ribbon_library()
        self.top = tk.Toplevel(app.root)
        self.top.title(i18n.tr("Атлеты"))
        self.top.geometry("700x460")
        nb = ttk.Notebook(self.top)
        nb.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        mine = tk.Frame(nb)
        banks = tk.Frame(nb)
        nb.add(mine, text=i18n.tr("Мои атлеты"))
        nb.add(banks, text=i18n.tr("Банки"))
        self._build_mine(mine)
        self._build_banks(banks)
        self.refresh()

    # === Вкладка «Мои атлеты» ===

    def _build_mine(self, parent):
        cols = ('name', 'me', 'samples', 'seen')
        self.tree = ttk.Treeview(parent, columns=cols, show='headings',
                                 selectmode='extended')
        for c, text, w in (('name', i18n.tr("Имя"), 240), ('me', i18n.tr("Это я"), 60),
                           ('samples', i18n.tr("Образцов"), 80),
                           ('seen', i18n.tr("Последний раз"), 160)):
            self.tree.heading(c, text=text)
            self.tree.column(c, width=w, anchor=tk.W)
        self.tree.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.tree.bind('<Double-Button-1>', lambda e: self.rename())
        bar = tk.Frame(parent)
        bar.pack(fill=tk.X, padx=4, pady=(0, 2))
        for text, cmd in ((i18n.tr("Переименовать"), self.rename),
                          (i18n.tr("Объединить"), self.merge),
                          (i18n.tr("Это я"), self.toggle_me),
                          (i18n.tr("Забыть"), self.forget)):
            tk.Button(bar, text=text, command=cmd).pack(side=tk.LEFT, padx=2)
        bar2 = tk.Frame(parent)
        bar2.pack(fill=tk.X, padx=4, pady=(0, 4))
        tk.Button(bar2, text=i18n.tr("Поделиться…"),
                  command=lambda: self.export(self._selected())).pack(side=tk.LEFT, padx=2)
        tk.Button(bar2, text=i18n.tr("Мой профиль…"),
                  command=self.export_me).pack(side=tk.LEFT, padx=2)
        tk.Label(bar2, text=i18n.tr("Хранится только на этом компьютере"),
                 fg='#777777').pack(side=tk.RIGHT)

    def refresh(self):
        self.rows = {r[0]: r for r in tm.library_rows(self.lib)}
        self.tree.delete(*self.tree.get_children())
        for aid, name, me, n, seen in self.rows.values():
            self.tree.insert('', tk.END, iid=aid,
                             values=(name, "★" if me else "", n, seen.replace('T', ' ')))
        self.refresh_banks()

    def _changed(self):
        self.refresh()
        self.app.need_update_attempts = True

    def _selected(self):
        return list(self.tree.selection())

    def _need(self, n):
        sel = self._selected()
        if len(sel) != n:
            messagebox.showinfo(i18n.tr("Атлеты"),
                                i18n.tr("Выберите атлетов в списке: {n}", n=n),
                                parent=self.top)
            return None
        return sel

    def rename(self):
        sel = self._need(1)
        if not sel:
            return
        aid = sel[0]
        name = simpledialog.askstring(i18n.tr("Переименовать"), i18n.tr("Имя атлета:"),
                                      initialvalue=self.lib.name(aid), parent=self.top)
        if name and name.strip():
            self.lib.rename(aid, name.strip())
            self._changed()

    def merge(self):
        sel = self._need(2)
        if not sel:
            return
        keep, other = tm.merge_order(self.rows, sel[0], sel[1])
        if not messagebox.askyesno(
                i18n.tr("Объединить"),
                i18n.tr("Это один человек: «{other}» станет «{keep}».\n"
                        "Образцы и подписи во всех днях перейдут к «{keep}».",
                        other=self.lib.name(other), keep=self.lib.name(keep)),
                parent=self.top):
            return
        self.lib.merge(keep, other)
        self._changed()

    def toggle_me(self):
        sel = self._need(1)
        if not sel:
            return
        self.lib.set_me(None if self.rows[sel[0]][2] else sel[0])
        self._changed()

    def forget(self):
        sel = self._need(1)
        if not sel:
            return
        aid = sel[0]
        name = self.lib.name(aid)
        if not messagebox.askyesno(
                i18n.tr("Забыть"),
                i18n.tr("Забыть атлета «{name}»? Его образцы удалятся с этого "
                        "компьютера, подписи в днях станут пустыми.", name=name),
                parent=self.top):
            return
        app = self.app
        if getattr(app, 'output_folder', None) and messagebox.askyesno(
                i18n.tr("Забыть"),
                i18n.tr("Убрать подписи «{name}» в текущем дне сразу?", name=name),
                parent=self.top):
            import day_athletes as da
            try:
                with app._day_lock():
                    day = da.load_day(app.output_folder)
                    if tm.drop_athlete(day, aid):
                        da.save_day(app.output_folder, day)
            except Exception as e:
                app.log(i18n.tr("Ошибка подписи атлета: {err}", err=e), logging.WARNING)
        self.lib.forget(aid)
        self._changed()

    # === Поделиться: банк / «Мой профиль» ===

    def _export_items(self):
        """[(ключ, подпись)] - мои атлеты с образцами, затем атлеты банков."""
        items = [(aid, name) for aid, name, _, n, _ in self.rows.values() if n]
        for e in self.lib.banks():
            for a in self.lib.bank_athletes(e['id']):
                if a['samples'] and not a['linked']:
                    items.append((a['key'], i18n.tr("{name} (банк «{bank}»)",
                                                    name=a['name'], bank=e.get('name') or '')))
        return items

    def export(self, preselected):
        items = self._export_items()
        if not items:
            messagebox.showinfo(i18n.tr("Поделиться"),
                                i18n.tr("Пока нечем делиться: у атлетов нет образцов. "
                                        "Подпишите попытки в ленте «Атлеты дня»."),
                                parent=self.top)
            return
        ExportDialog(self, items, set(preselected))

    def export_me(self):
        me = self.lib.me()
        if me is None:
            messagebox.showinfo(i18n.tr("Мой профиль"),
                                i18n.tr("Отметьте себя в списке кнопкой «Это я»."),
                                parent=self.top)
            return
        if not self.lib.samples(me)['vest'].shape[0]:
            messagebox.showinfo(i18n.tr("Мой профиль"),
                                i18n.tr("У вас пока нет образцов. Подпишите свои "
                                        "попытки в ленте «Атлеты дня»."),
                                parent=self.top)
            return
        name = self.lib.name(me)
        path = filedialog.asksaveasfilename(
            parent=self.top, title=i18n.tr("Сохранить мой профиль"),
            defaultextension='.npz', filetypes=BANK_FILETYPES,
            initialfile=bm.safe_filename(i18n.tr("{name} - профиль", name=name)))
        if not path:
            return
        try:
            self.lib.export_bank([me], path, name, name, kind='profile',
                                 bank_id=bm.profile_export_id(self.lib, me))
        except (OSError, al.LibraryError, ValueError) as e:
            messagebox.showerror(i18n.tr("Мой профиль"), str(e), parent=self.top)
            return
        messagebox.showinfo(
            i18n.tr("Мой профиль"),
            i18n.tr("Профиль сохранён: {file}\nВ файле только признаки внешности "
                    "(без видео и фото). Его можно отправить тренеру или другу: "
                    "в «Атлеты… → Банки → Импорт…» вас будут узнавать.",
                    file=os.path.basename(path)),
            parent=self.top)

    # === Вкладка «Банки» ===

    def _build_banks(self, parent):
        cols = ('author', 'version', 'info')
        self.btree = ttk.Treeview(parent, columns=cols, show='tree headings',
                                  selectmode='browse')
        self.btree.heading('#0', text=i18n.tr("Банк / атлет"))
        self.btree.column('#0', width=260)
        for c, text, w in (('author', i18n.tr("Автор"), 140),
                           ('version', i18n.tr("Версия"), 60),
                           ('info', i18n.tr("Связь"), 200)):
            self.btree.heading(c, text=text)
            self.btree.column(c, width=w, anchor=tk.W)
        self.btree.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        bar = tk.Frame(parent)
        bar.pack(fill=tk.X, padx=4, pady=(0, 2))
        for text, cmd in ((i18n.tr("Импорт…"), self.import_bank),
                          (i18n.tr("Выше"), lambda: self.move_bank(-1)),
                          (i18n.tr("Ниже"), lambda: self.move_bank(1)),
                          (i18n.tr("Связать…"), self.link_athlete),
                          (i18n.tr("Отвязать"), self.unlink_athlete),
                          (i18n.tr("Удалить банк"), self.remove_bank)):
            tk.Button(bar, text=text, command=cmd).pack(side=tk.LEFT, padx=2)
        tk.Label(parent, text=i18n.tr("Сначала подписи дня, затем мои атлеты, "
                                      "затем банки сверху вниз"),
                 fg='#777777').pack(anchor=tk.W, padx=6, pady=(0, 4))

    def refresh_banks(self):
        if not hasattr(self, 'btree'):
            return
        open_ids = {i for i in self.btree.get_children() if self.btree.item(i, 'open')}
        self.btree.delete(*self.btree.get_children())
        names = {aid: r[1] for aid, r in self.rows.items()}
        for bank_id, name, author, version, n, kind in bm.bank_rows(self.lib):
            label = name if kind != 'profile' else i18n.tr("{name} (профиль)", name=name)
            self.btree.insert('', tk.END, iid=bank_id, text=label,
                              values=(author, version, i18n.tr("атлетов: {n}", n=n)),
                              open=bank_id in open_ids)
            for a in self.lib.bank_athletes(bank_id):
                if a['linked']:
                    info = "= " + names.get(a['linked'], '')
                elif not a['samples']:
                    info = i18n.tr("другая версия модели, не используется")
                else:
                    info = ''
                self.btree.insert(bank_id, tk.END, iid=a['key'], text=a['name'],
                                  values=('', '', info))

    def _sel_bank(self):
        sel = self.btree.selection()
        if not sel:
            return None
        iid = sel[0]
        return self.btree.parent(iid) or iid

    def _sel_bank_athlete(self):
        sel = self.btree.selection()
        if not sel or not self.btree.parent(sel[0]):
            messagebox.showinfo(i18n.tr("Банки"),
                                i18n.tr("Выберите атлета внутри банка."), parent=self.top)
            return None
        return sel[0]

    def import_bank(self):
        path = filedialog.askopenfilename(parent=self.top, title=i18n.tr("Импорт банка"),
                                          filetypes=BANK_FILETYPES)
        if not path:
            return
        try:
            bank = al.AthleteLibrary.read_bank(path)
        except al.BankFormatError:
            messagebox.showerror(i18n.tr("Импорт банка"),
                                 i18n.tr("Файл не похож на банк атлетов FreestyleParser."),
                                 parent=self.top)
            return
        ImportDialog(self, path, bank)

    def move_bank(self, delta):
        bank_id = self._sel_bank()
        if bank_id is None:
            return
        self.lib.move_bank(bank_id, delta)
        self._changed()
        if self.btree.exists(bank_id):
            self.btree.selection_set(bank_id)

    def remove_bank(self):
        bank_id = self._sel_bank()
        if bank_id is None:
            return
        name = self.btree.item(bank_id, 'text')
        if not messagebox.askyesno(
                i18n.tr("Удалить банк"),
                i18n.tr("Удалить банк «{name}» с этого компьютера? Подписи в днях "
                        "останутся, связи с вашими атлетами вернутся, если "
                        "импортировать его снова.", name=name),
                parent=self.top):
            return
        self.lib.remove_bank(bank_id)
        self._changed()

    def link_athlete(self):
        key = self._sel_bank_athlete()
        if not key:
            return
        bank_id, bid = key.split(':', 1)
        choices = sorted(self.rows.values(), key=lambda r: r[1].casefold())
        if not choices:
            return
        LinkDialog(self, bank_id, bid, self.btree.item(key, 'text'), choices)

    def unlink_athlete(self):
        key = self._sel_bank_athlete()
        if not key:
            return
        bank_id, bid = key.split(':', 1)
        bm.apply_links(self.lib, bank_id, {bid: None})
        self._changed()


class _Modal:
    def __init__(self, owner, title):
        self.owner = owner
        self.lib = owner.lib
        self.top = tk.Toplevel(owner.top)
        self.top.title(title)
        self.top.transient(owner.top)
        self.top.bind('<Escape>', lambda e: self.top.destroy())

    def _buttons(self, ok_text, ok):
        bar = tk.Frame(self.top)
        bar.pack(fill=tk.X, padx=8, pady=8)
        tk.Button(bar, text=i18n.tr("Отмена"),
                  command=self.top.destroy).pack(side=tk.RIGHT, padx=2)
        tk.Button(bar, text=ok_text, command=ok).pack(side=tk.RIGHT, padx=2)
        self.top.grab_set()


class ExportDialog(_Modal):
    """Поделиться: какие атлеты, название, автор, новый банк или новая
    версия выпущенного (тот же bank_id - у получателей заменит старый)."""

    def __init__(self, owner, items, preselected):
        super().__init__(owner, i18n.tr("Поделиться"))
        self.items = items
        tk.Label(self.top, text=i18n.tr("Атлеты в банке:")).pack(anchor=tk.W, padx=8, pady=(8, 0))
        self.lb = tk.Listbox(self.top, selectmode=tk.MULTIPLE, height=10, exportselection=False)
        for i, (key, label) in enumerate(items):
            self.lb.insert(tk.END, label)
            if not preselected or key in preselected:
                self.lb.selection_set(i)
        self.lb.pack(fill=tk.BOTH, expand=True, padx=8)
        form = tk.Frame(self.top)
        form.pack(fill=tk.X, padx=8, pady=6)
        self.prev = bm.export_choices(self.lib)
        self.kinds = [i18n.tr("Новый банк")] + [
            i18n.tr("Новая версия: {name} (v{version})", name=n, version=nxt)
            for _, n, _, nxt in self.prev]
        tk.Label(form, text=i18n.tr("Банк:")).grid(row=0, column=0, sticky=tk.W)
        self.kind = ttk.Combobox(form, values=self.kinds, state='readonly', width=36)
        self.kind.current(0)
        self.kind.grid(row=0, column=1, sticky=tk.W)
        self.kind.bind('<<ComboboxSelected>>', self._on_kind)
        self.name = tk.StringVar(value=i18n.tr("Мои атлеты"))
        self.author = tk.StringVar(value=bm.last_author(self.lib))
        for r, (text, var) in enumerate(((i18n.tr("Название:"), self.name),
                                         (i18n.tr("Автор:"), self.author)), start=1):
            tk.Label(form, text=text).grid(row=r, column=0, sticky=tk.W)
            tk.Entry(form, textvariable=var, width=38).grid(row=r, column=1, sticky=tk.W)
        tk.Label(self.top, wraplength=460, justify=tk.LEFT, fg='#a05000',
                 text=i18n.tr("В файле признаки внешности атлетов (без видео и фото). "
                              "Делитесь только с согласия этих людей.")
                 ).pack(anchor=tk.W, padx=8)
        self._buttons(i18n.tr("Сохранить…"), self.save)

    def _on_kind(self, _e=None):
        i = self.kind.current()
        if i > 0:
            self.name.set(self.prev[i - 1][1])

    def save(self):
        keys = [self.items[i][0] for i in self.lb.curselection()]
        if not keys:
            messagebox.showinfo(i18n.tr("Поделиться"),
                                i18n.tr("Выберите атлетов в списке: {n}", n=1), parent=self.top)
            return
        name = self.name.get().strip() or i18n.tr("Мои атлеты")
        i = self.kind.current()
        bank_id = self.prev[i - 1][0] if i > 0 else None
        path = filedialog.asksaveasfilename(
            parent=self.top, title=i18n.tr("Сохранить банк"), defaultextension='.npz',
            filetypes=BANK_FILETYPES, initialfile=bm.safe_filename(name))
        if not path:
            return
        try:
            self.lib.export_bank(keys, path, name, self.author.get().strip(),
                                 bank_id=bank_id)
        except (OSError, al.LibraryError, ValueError) as e:
            messagebox.showerror(i18n.tr("Поделиться"), str(e), parent=self.top)
            return
        self.top.destroy()
        messagebox.showinfo(i18n.tr("Поделиться"),
                            i18n.tr("Банк сохранён: {file}, атлетов: {n}.",
                                    file=os.path.basename(path), n=len(keys)),
                            parent=self.owner.top)


class ImportDialog(_Modal):
    """Импорт банка: сводка и для каждого атлета банка - «это мой
    атлет …» (подсказка по имени / похожести, подтверждает пользователь)."""

    def __init__(self, owner, path, bank):
        super().__init__(owner, i18n.tr("Импорт банка"))
        self.path, self.bank = path, bank
        s = al.AthleteLibrary.bank_summary(bank)
        lines = [i18n.tr("«{name}», автор: {author}, версия {version}",
                         name=s['name'], author=s['author'] or '—', version=s['version']),
                 i18n.tr("Атлетов: {n}, образцов: {samples}",
                         n=s['athletes'], samples=s['samples'])]
        if s['compatible'] < s['samples']:
            lines.append(i18n.tr("Образцов другой версии модели (не используются): {n}",
                                 n=s['samples'] - s['compatible']))
        old = next((b for b in self.lib.banks() if b['id'] == bank['meta']['bank_id']), None)
        if old is not None:
            lines.append(i18n.tr("Уже подключён в версии {version} - будет заменён.",
                                 version=old.get('version')))
        tk.Label(self.top, text="\n".join(lines), justify=tk.LEFT).pack(anchor=tk.W, padx=8, pady=8)
        rows = bm.suggest_links(self.lib, bank)
        self.locals = sorted(((aid, r[1]) for aid, r in owner.rows.items()),
                             key=lambda x: x[1].casefold())
        values = [i18n.tr("— новый человек —")] + [n for _, n in self.locals]
        self.choices = []
        if rows:
            tk.Label(self.top, text=i18n.tr("Кто это у вас:")).pack(anchor=tk.W, padx=8)
            grid = self._rows_frame(len(rows))
            for r, row in enumerate(rows):
                tk.Label(grid, text=row['name'] or '?').grid(row=r, column=0, sticky=tk.W)
                if row['reason'] == bm.SAME_ID:
                    tk.Label(grid, text=_reason_text(row), fg='#777777').grid(
                        row=r, column=1, columnspan=2, sticky=tk.W)
                    continue
                cb = ttk.Combobox(grid, values=values, state='readonly', width=28)
                idx = next((i + 1 for i, (aid, _) in enumerate(self.locals)
                            if aid == row['local']), 0)
                cb.current(idx)
                cb.grid(row=r, column=1, sticky=tk.W, padx=4)
                tk.Label(grid, text=_reason_text(row), fg='#777777').grid(
                    row=r, column=2, sticky=tk.W)
                self.choices.append((row['id'], cb))
        self._buttons(i18n.tr("Импортировать"), self.do_import)

    def _rows_frame(self, n, visible=12, row_h=28):
        """Рамка для строк атлетов; больше visible - с прокруткой
        (банк соревнования - десятки людей)."""
        if n <= visible:
            f = tk.Frame(self.top)
            f.pack(fill=tk.BOTH, expand=True, padx=8)
            return f
        box = tk.Frame(self.top)
        box.pack(fill=tk.BOTH, expand=True, padx=8)
        canvas = tk.Canvas(box, height=visible * row_h, highlightthickness=0)
        sb = ttk.Scrollbar(box, orient=tk.VERTICAL, command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        f = tk.Frame(canvas)
        canvas.create_window((0, 0), window=f, anchor=tk.NW)
        f.bind('<Configure>', lambda e: canvas.configure(
            scrollregion=canvas.bbox('all'), width=f.winfo_reqwidth()))
        return f

    def do_import(self):
        try:
            bank_id = self.lib.import_bank(self.path)
        except al.BankVersionError as e:
            messagebox.showinfo(i18n.tr("Импорт банка"),
                                i18n.tr("Этот банк уже подключён в версии {installed}, "
                                        "файл не новее ({offered}).",
                                        installed=e.installed, offered=e.offered),
                                parent=self.top)
            return
        except (OSError, al.LibraryError) as e:
            messagebox.showerror(i18n.tr("Импорт банка"), str(e), parent=self.top)
            return
        links = {}
        for bid, cb in self.choices:
            i = cb.current()
            links[bid] = self.locals[i - 1][0] if i > 0 else None
        bm.apply_links(self.lib, bank_id, links)
        self.top.destroy()
        self.owner._changed()


class LinkDialog(_Modal):
    """«Это тот же человек»: атлет банка -> мой атлет."""

    def __init__(self, owner, bank_id, bank_athlete_id, label, rows):
        super().__init__(owner, i18n.tr("Связать"))
        self.bank_id, self.bid, self.rows = bank_id, bank_athlete_id, rows
        tk.Label(self.top, text=i18n.tr("«{name}» из банка - это:", name=label)
                 ).pack(anchor=tk.W, padx=8, pady=(8, 2))
        self.cb = ttk.Combobox(self.top, values=[r[1] for r in rows], state='readonly',
                               width=32)
        self.cb.current(0)
        self.cb.pack(anchor=tk.W, padx=8)
        self._buttons(i18n.tr("Связать"), self.ok)

    def ok(self):
        aid = self.rows[self.cb.current()][0]
        bm.apply_links(self.lib, self.bank_id, {self.bid: aid})
        self.top.destroy()
        self.owner._changed()
