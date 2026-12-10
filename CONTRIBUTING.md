# Contributing to FreestyleParser

Thanks for your interest! Bug reports, camera compatibility reports and ideas are welcome in [Issues](https://github.com/aershov/freestyleparser/issues/new/choose). English and Russian are both fine.

## Run from source

Python 3.10–3.13 with Tk (on macOS: `brew install python@3.13 python-tk@3.13`).

```bash
python3 -m venv env
source env/bin/activate          # Windows: env\Scripts\activate
pip install -r requirements.txt
python download_ffmpeg.py        # ffmpeg/ffprobe into bin/
python app.py
```

`python build.py` builds a standalone app with PyInstaller (the same script CI uses for releases).

## Before opening a pull request

```bash
pip install -r requirements-dev.txt
python tools/check_locales.py   # every UI string has an English translation
ruff check .
pytest -q
```

CI runs the same checks on every pull request. Full builds run on pull requests only when packaging changes (`requirements.txt`, `build.py`, `installer/`, `tools/`, workflows) or with the `full-build` label.

## Two languages: Russian and English

Everything the user sees exists in both languages:

- UI strings are wrapped in `i18n.tr("Русский текст")`: the Russian text itself is the key. Use named placeholders: `i18n.tr("Найдено {n} попыток", n=count)`.
- Every new key gets its English translation in `locales/en.json` in the same commit. Copy placeholders such as `{name}` and `{t:.1f}` exactly. `locales/ru.json` stays empty (the key is the Russian text).
- Don't rename or retranslate existing keys: that breaks the link with the code.
- User-facing documentation changes go to both `README.md` (Russian) and `README.en.md` (English).

More project rules (release process, file list) are in [AGENTS.md](AGENTS.md).

## Adding a new interface language

Copy `locales/en.json` to `locales/<code>.json`, translate the values and set `lang.name` to the language's own name. It appears in the 🌐 switcher automatically.

---

**Кратко по-русски.** Запуск из исходников и проверки — выше. Перед PR: `python tools/check_locales.py`, `ruff check .`, `pytest -q`. Пользовательский текст — через `i18n.tr("Русский текст")`, новый ключ сразу с переводом в `locales/en.json`. Подробные правила — в [AGENTS.md](AGENTS.md).
