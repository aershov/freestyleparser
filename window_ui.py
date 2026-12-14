"""Оформление окна: сворачиваемые панели (кнопка «−/+» в шапке), справка
(«?» в шапке блока, HTML-справка в браузере на языке интерфейса),
панель «Логи» (построение, копирование, показ/скрытие), кнопки «−/+» и
«?» в шапках панелей (_decorate_panels), всплывающие подсказки и единый
обработчик колеса мыши/тачпада для скроллируемых панелей. Вынесено из
app.py без изменения поведения.

Методы приложения - в WindowUiMixin (FreestyleParserApp наследует его).
Mixin опирается на атрибуты приложения: root, _app_folder, log, main_frame/
top_frame, frame_files/frame_roi/frame_output/frame_attempts (шапки
панелей), скроллируемые канвасы left_canvas/attempts_canvas. Панель логов
(frame_logs_wrap, logs_btn, log_text) создаёт _build_log_panel.
"""

import os
import pathlib
import subprocess
import sys
import tkinter as tk
import traceback
from tkinter import font as tkfont
from tkinter import messagebox, ttk

import i18n


def popup_position(wx, wy, ww, wh, pw, ph, sx, sy, sw, sh, side='below', gap=6):
    """Место всплывающего окна размером (pw, ph) у виджета (wx, wy, ww,
    wh) в видимой области экрана (sx, sy, sw, sh). side='right' - справа
    от виджета, при нехватке места - слева; 'below' - под виджетом, при
    нехватке места - над ним. В любом случае не за краем экрана. -> (x, y)."""
    if side == 'right':
        x = wx + ww + gap
        if x + pw > sx + sw:
            x = wx - gap - pw
        y = wy - 40
    else:
        x = wx + 12
        y = wy + wh + 4
        if y + ph > sy + sh:
            y = wy - gap - ph
    x = max(sx, min(x, sx + sw - pw))
    y = max(sy, min(y, sy + sh - ph))
    return int(x), int(y)


def place_popup(widget, tw, side='below'):
    """Ставит уже заполненное всплывающее окно tw у виджета в видимой
    области экрана (размер окна известен после update_idletasks)."""
    tw.update_idletasks()
    x, y = popup_position(
        widget.winfo_rootx(), widget.winfo_rooty(), widget.winfo_width(),
        widget.winfo_height(), tw.winfo_reqwidth(), tw.winfo_reqheight(),
        widget.winfo_vrootx(), widget.winfo_vrooty(),
        widget.winfo_vrootwidth() or widget.winfo_screenwidth(),
        widget.winfo_vrootheight() or widget.winfo_screenheight(), side)
    tw.wm_geometry(f"+{x}+{y}")
    tw.deiconify()


class WindowUiMixin:
    """Сворачивание панелей, справка, логи, подсказки, колесо мыши
    (см. docstring модуля)."""

    # === Сворачиваемые панели и справка ===

    def _make_collapsible(self, frame):
        """Схлопывание панели: маленькая кнопка '-/+' (тонкий бордер)
        справа на линии заголовка рамки - отдельной строки под шапку нет,
        кнопки видны и в свёрнутом виде. Туда же _add_help_badge ставит
        '?'. На Tk 9 pack_forget не пересчитывает высоту контейнера,
        поэтому при сворачивании фиксируем высоту."""
        frame._collapse_info = {}
        header = tk.Frame(frame)
        frame._collapse_header = header
        # bordermode='outside': координаты от края рамки, т.е. на строке
        # заголовка LabelFrame, а не под ней
        header.place(relx=1.0, x=-6, y=0, anchor='ne', bordermode='outside')
        btn = tk.Label(header, text='−', cursor='hand2',
                       font=('Arial', 10, 'bold'), padx=5, pady=0,
                       bd=1, relief='solid', bg='#f0f0f0')
        btn.pack(side=tk.RIGHT, padx=(3, 2))

        def toggle(_=None):
            frame._open = not getattr(frame, '_open', True)
            btn.config(text='−' if frame._open else '+')
            for w in frame.winfo_children():
                if w is header:
                    continue
                if frame._open:
                    info = frame._collapse_info.get(w)
                    if info:
                        try:
                            w.pack(**info)
                        except tk.TclError:
                            pass
                else:
                    if w not in frame._collapse_info:
                        try:
                            frame._collapse_info[w] = w.pack_info()
                        except tk.TclError:
                            pass
                    w.pack_forget()
            if frame._open:
                frame.pack_propagate(True)
                frame.configure(height=0)
            else:
                frame.pack_propagate(False)
                # высота свёрнутой рамки = строка заголовка + бордер
                title_h = tkfont.nametofont('TkDefaultFont').metrics('linespace')
                frame.configure(height=max(title_h, header.winfo_reqheight()) + 6)
                # фоновые апдейты могут перепаковать детей - повторно скрываем
                frame.winfo_toplevel().after_idle(rehide)

        def rehide():
            if not getattr(frame, '_open', True):
                for w in frame.winfo_children():
                    if w is not header and w.winfo_ismapped():
                        w.pack_forget()

        btn.bind('<Button-1>', toggle)
        frame._collapse_btn = btn
        frame._collapse_toggle = toggle
        return toggle

    def _open_help(self, anchor=None):
        """Открывает HTML-справку в браузере на языке интерфейса
        (docs/help.html - ru, docs/help.en.html - en; в PyInstaller - из
        распакованного бандла). anchor - id раздела (#files, #params, ...).
        macOS отдаёт браузеру file://-URL без query/fragment, поэтому для
        якоря копируем справку во временный файл, вшивая в неё автоскролл
        к разделу; без якоря открываем оригинал как есть."""
        import webbrowser
        base = getattr(sys, '_MEIPASS', None) or os.path.dirname(
            os.path.abspath(__file__))
        # справка на языке интерфейса: help.<lang>.html, fallback - ru
        lang = i18n.get_language()
        help_path = os.path.join(base, 'docs', f'help.{lang}.html')
        if not os.path.exists(help_path):
            help_path = os.path.join(base, 'docs', 'help.html')
        if not os.path.exists(help_path):
            messagebox.showinfo(i18n.tr("Справка"),
                                i18n.tr("Файл справки не найден: {path}", path=help_path))
            return
        open_path = help_path
        if anchor:
            try:
                import tempfile
                with open(help_path, encoding='utf-8') as f:
                    html = f.read()
                inject = (
                    '<script>window.addEventListener("load",function(){'
                    'var e=document.getElementById("' + anchor + '");'
                    'if(e){e.scrollIntoView();}});</script>')
                html = html.replace('</body>', inject + '</body>')
                fd, tmp = tempfile.mkstemp(suffix='.html', prefix='fshelp_')
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    f.write(html)
                open_path = tmp
            except Exception:
                open_path = help_path   # не смогли - открываем без якоря
        # file://-URL: Windows-путь с backslash и кириллицей требует
        # правильного процентного кодирования
        uri = pathlib.Path(open_path).as_uri()
        if sys.platform == 'darwin':
            # webbrowser/open() на macOS не активирует браузер надёжно;
            # 'open location' - штатный URL-путь; Popen не ждёт -
            # фокус остаётся в браузере, а не возвращается в приложение
            try:
                subprocess.Popen(['osascript', '-e', f'open location "{uri}"'])
                return
            except Exception:
                pass
        try:
            webbrowser.open(uri)
        except Exception:
            webbrowser.open('file:///' + open_path.replace('\\', '/'))

    def _add_help_badge(self, frame, anchor, tooltip=None):
        """Кнопка '?' в шапке блока: открывает справку на разделе anchor.
        У сворачиваемых панелей - на линии заголовка слева от '-/+',
        у остальных - в правом верхнем углу под заголовком."""
        header = getattr(frame, '_collapse_header', None)
        badge = tk.Label(header or frame, text='?', cursor='hand2',
                         font=('Arial', 10, 'bold'), padx=5, pady=0,
                         bd=1, relief='solid', fg='#0b57d0',
                         bg='#f0f0f0')
        if header is not None:
            badge.pack(side=tk.RIGHT, padx=(3, 0))
        else:
            badge.place(relx=1.0, x=-36, y=2, anchor='ne')
        badge.bind('<Button-1>', lambda e: self._open_help(anchor))
        if tooltip:
            self._attach_tooltip(badge, tooltip)
        return badge

    # === Всплывающие подсказки ===

    def _attach_tooltip(self, widget, text):
        """Простой всплывающий хинт при наведении"""
        tip = {'tw': None}

        def enter(_):
            if tip['tw']:
                return
            # tr() возвращает TrStr (ключ+аргументы): переводим в момент
            # наведения - тултипы следуют за сменой языка в рантайме
            shown = i18n.tr(text.key, **text.args) if isinstance(text, i18n.TrStr) else text
            tw = tk.Toplevel(widget)
            tw.wm_overrideredirect(True)
            tw.withdraw()
            tk.Label(tw, text=shown, bg="#ffffe0", relief="solid", borderwidth=1,
                     justify=tk.LEFT, font=('Arial', 9)).pack()
            place_popup(widget, tw, 'below')
            tip['tw'] = tw

        def leave(_):
            if tip['tw']:
                tip['tw'].destroy()
                tip['tw'] = None

        widget.bind('<Enter>', enter)
        widget.bind('<Leave>', leave)

    def _bind_tooltip(self, widget, text):
        """Прежнее имя для подсказок плиток/чипов атлетов - та же
        реализация, что _attach_tooltip (раньше была второй копией без
        перевода TrStr и со сдвигом на пару пикселей)."""
        self._attach_tooltip(widget, text)

    # === Панель «Логи» ===

    def _toggle_logs(self):
        """Показать/скрыть панель логов (скрываем pane PanedWindow)"""
        if getattr(self, '_logs_visible', False):
            self.main_frame.paneconfigure(self.frame_logs_wrap, hide=True)
            self.logs_btn.config(text=i18n.tr('▸ Логи'))
            self._logs_visible = False
        else:
            # Tk 9 не перераспределяет pane по reqsize - пересоздаём pane
            # и жёстко фиксируем сайфш: верхняя панель занимает всё, кроме
            # 1/6 высоты окна (панель логов = 1/6 экрана приложения)
            total = self.root.winfo_height()
            h = max(120, int(total / 6))
            self.main_frame.forget(self.frame_logs_wrap)
            self.main_frame.add(self.frame_logs_wrap, height=h, minsize=80,
                                stretch='never')

            def _assert_height():
                try:
                    # Классический PanedWindow при пере-добавлении pane
                    # НЕ растягивает панели - остаётся пустое место.
                    # Явно задаём высоты обеим панелям.
                    self.main_frame.paneconfigure(self.top_frame,
                                                  height=total - h - 6)
                    self.main_frame.paneconfigure(self.frame_logs_wrap,
                                                  height=h)
                except tk.TclError:
                    pass
            self.root.after(30, _assert_height)
            self.root.after(200, _assert_height)
            self.logs_btn.config(text=i18n.tr('▾ Логи'))
            self._logs_visible = True
        self.logs_btn.lift()

    def _show_logs(self):
        """Открывает панель логов на последней строке; открытую не трогает."""
        if getattr(self, '_logs_visible', False):
            return
        self._toggle_logs()
        # после _assert_height (200 мс): высота панели уже окончательная,
        # иначе последние строки остаются ниже видимой области
        self.root.after(250, lambda: self.log_text.see(tk.END))

    # === Построение панели «Логи» и оформление шапок панелей ===

    def _build_log_panel(self):
        """Панель «Логи»: язычок внизу окна, текст с прокруткой,
        копирование (кнопка и правый клик)."""
        # === ЛОГИ ===
        # Логи: сворачиваемая панель, по умолчанию скрыта.
        # Кнопка-язычок живёт в постоянной полосе внизу окна (под ней
        # зарезервировано 34px в отступе main_frame) - на низком окне
        # контент скроллится и никогда не оказывается под язычком.
        self.logs_bar = tk.Frame(self.root)
        self.logs_bar.place(relx=0.0, rely=1.0, x=14, y=-10,
                            anchor='sw', relwidth=1.0, width=-28, height=24)
        self.logs_btn = tk.Label(self.logs_bar, text=i18n.tr('▸ Логи'),
                                 cursor='hand2', font=('Arial', 10, 'bold'),
                                 padx=4, bg='#e8e8e8')
        self.logs_btn.pack(side=tk.LEFT, anchor='sw')
        self.logs_btn.bind('<Button-1>', lambda e: self._toggle_logs())
        self.frame_logs_wrap = tk.Frame(self.main_frame)
        self.main_frame.add(self.frame_logs_wrap)
        self.frame_logs = tk.LabelFrame(self.frame_logs_wrap, text=i18n.tr("Логи"))
        self.frame_logs.pack(fill=tk.BOTH, expand=True)
        # панель скрыта по умолчанию (прячем саму pane PanedWindow)
        self._logs_visible = False
        self.main_frame.paneconfigure(self.frame_logs_wrap, hide=True)

        # Копирование из панели логов: на Windows Ctrl+C в readonly Text
        # работает нестабильно - даём явные способы (кнопка + правый клик)
        copy_bar = tk.Frame(self.frame_logs)
        copy_bar.pack(side="top", fill="x")
        def _log_copy_all():
            self.root.clipboard_clear()
            self.root.clipboard_append(self.log_text.get('1.0', 'end-1c'))
            self.log(i18n.tr("Логи скопированы в буфер обмена"))
        copy_btn = tk.Button(copy_bar, text=i18n.tr("📋 Копировать всё"),
                             command=_log_copy_all)
        copy_btn.pack(side="right", padx=4, pady=2)
        self._attach_tooltip(copy_btn,
                             i18n.tr("Скопировать весь лог в буфер обмена\n"
                                     "(правый клик по тексту - копировать выделенное)"))
        def _log_copy_selection():
            try:
                txt = self.log_text.get('sel.first', 'sel.last')
            except tk.TclError:
                return
            if txt:
                self.root.clipboard_clear()
                self.root.clipboard_append(txt)

        # Создаем текстовое поле для логов с прокруткой
        self.log_text = tk.Text(self.frame_logs, height=6, wrap=tk.WORD)
        self.log_scrollbar = ttk.Scrollbar(self.frame_logs, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=self.log_scrollbar.set)

        # Размещаем текстовое поле и скроллбар
        self.log_text.pack(side="left", fill="both", expand=True)
        self.log_scrollbar.pack(side="right", fill="y")

        # Делаем текстовое поле только для чтения
        self.log_text.configure(state='disabled')
        log_menu = tk.Menu(self.log_text, tearoff=0)
        log_menu.add_command(label=i18n.tr("Копировать"),
                             command=_log_copy_selection)
        log_menu.add_command(label=i18n.tr("Копировать всё"),
                             command=_log_copy_all)
        self.log_text.bind('<Button-3>',
                           lambda e: log_menu.tk_popup(e.x_root, e.y_root))
        self.log_text.bind('<Control-a>',
                           lambda e: (self.log_text.tag_add('sel', '1.0', 'end-1c'), 'break')[1])

    def _decorate_panels(self):
        """Кнопки «−/+» (сворачивание) и «?» (справка) в шапках панелей."""
        # Схлопываемые панели левого блока (кнопка '-/+' в шапке)
        for f in (self.frame_files, self.frame_roi, self.frame_output):
            self._make_collapsible(f)

        # Справка '?' в шапке каждого блока - открывает справку
        # на соответствующем разделе docs/help.html
        self._add_help_badge(self.frame_files, 'files',
                             i18n.tr("Справка: Файлы"))
        self._add_help_badge(self.frame_roi, 'roi',
                             i18n.tr("Справка: Область интереса"))
        self._add_help_badge(self.frame_output, 'params',
                             i18n.tr("Справка: Настройки обработки"))
        self._add_help_badge(self.frame_attempts, 'player',
                             i18n.tr("Справка: попытки и плеер"))
        self._add_help_badge(self.frame_logs, 'logs',
                             i18n.tr("Справка: Логи"))


    # === Колесо мыши / тачпад ===

    def _wheel_target(self, widget):
        """Скроллируемый канвас, в котором находится виджет (по цепочке
        родителей), или None"""
        targets = (self.left_canvas, self.attempts_canvas)
        w = widget
        while w is not None:
            if w in targets:
                return w
            w = getattr(w, 'master', None)
        return None

    def _setup_wheel_scrolling(self):
        """Один глобальный обработчик колеса: скроллит тот канвас, над которым
        курсор - включая дочерние виджеты панелей (Enter/Leave на канвасе не
        ловил: переход на ребёнок давал Leave и отключал скролл)."""
        debug = bool(os.environ.get('FREESTYLE_WHEEL_DEBUG'))
        dbg_log = os.path.join(self._app_folder, 'wheel_debug.log')

        def dbg(msg):
            if debug:
                try:
                    with open(dbg_log, 'a', encoding='utf-8') as f:
                        f.write(msg + '\n')
                except OSError:
                    pass

        def on_wheel(e):
            try:
                cls = e.widget.winfo_class()
                dbg(f"wheel cls={cls} delta={e.delta!r} w={e.widget} "
                    f"target={self._wheel_target(e.widget)}")
                if cls in ('Listbox', 'Text'):
                    return  # виджет скроллится сам
                canvas = self._wheel_target(e.widget)
                if canvas is not None:
                    canvas.yview_scroll(-1 if getattr(e, 'delta', 0) > 0 else 1,
                                        'units')
            except tk.TclError:
                pass
            except Exception:
                dbg('wheel handler error: ' + traceback.format_exc())

        pend = {'canvas': None, 'dy': 0, 'after_id': None}

        def on_touchpad_scroll(e):
            # Tk 9 на macOS: тачпад/тачпад-жесты мыши дают <TouchpadScroll>,
            # а не <MouseWheel>. Дельта упакована как (dX << 16) | (dY & 0xffff),
            # dY - малые точные значения (±1..±30); направление инвертировано
            # (см. tk::PreciseScrollDeltas в Tk 9).
            # Ивенты идут с частотой тачпада (~120 Гц) - перерисовка канваса
            # на каждый дёргает; накапливаем и применяем раз в ~16 мс.
            try:
                cls = e.widget.winfo_class()
                if cls in ('Listbox', 'Text', 'Scrollbar', 'TScrollbar'):
                    return  # скроллятся сами / нативная обработка
                canvas = self._wheel_target(e.widget)
                if canvas is None:
                    return
                raw = int(getattr(e, 'delta', 0) or 0)
                low = raw & 0xffff
                dy = low if low < 0x8000 else low - 0x10000
                if not dy:
                    return
                pend['canvas'] = canvas
                pend['dy'] += dy
                if pend['after_id'] is None:
                    pend['after_id'] = self.root.after(16, _flush_touchpad)
            except tk.TclError:
                pass
            except Exception:
                dbg('touchpad handler error: ' + traceback.format_exc())

        def _flush_touchpad():
            pend['after_id'] = None
            canvas, dy = pend['canvas'], pend['dy']
            pend['dy'] = 0
            if canvas is None or not dy:
                return
            try:
                # у canvas yview scroll не умеет pixels - скроллим
                # через moveto (как tk::ScrollByPixels в Tk 9)
                frac = canvas.yview()[0]
                h = canvas.winfo_height() or 1
                # скорость прокрутки - половина нативной (по отзыву)
                canvas.yview_moveto(frac - dy / h / 2)
            except tk.TclError:
                pass

        def on_wheel_x11(e):
            try:
                canvas = self._wheel_target(e.widget)
                if canvas is not None:
                    canvas.yview_scroll(-1 if e.num == 4 else 1, 'units')
            except tk.TclError:
                pass
        self.root.bind_all('<MouseWheel>', on_wheel)
        # TouchpadScroll - тип события Tk 9 (macOS CI-сборка собрана на Tk 8.6,
        # там его нет) - bind падал с "bad event type or keysym"
        try:
            self.root.bind_all('<TouchpadScroll>', on_touchpad_scroll)
        except tk.TclError:
            pass
        self.root.bind_all('<Button-4>', on_wheel_x11)
        self.root.bind_all('<Button-5>', on_wheel_x11)
