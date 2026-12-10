# FreestyleParser

**English** · [Русский](README.md)

![FreestyleParser: attempts cut from one training session](docs/img/main-window.jpg)

**A desktop app that finds your freestyle kayaking attempts in training videos and cuts them out, straight from the camera's memory card, so you can review your technique instead of scrubbing through hours of footage.**

Many paddlers never review their rides because cutting a session into attempts takes hours. FreestyleParser watches the wave for you: you outline the spot where tricks happen, press Process, and get one short clip per attempt, ready to watch, rate and sort by athlete.

- **Works on the memory card.** Pick the files on the SD card or USB stick, no need to copy gigabytes to your computer first.
- **Finds attempts automatically.** A neural network (YOLO) detects the kayaker inside the zone you outlined and cuts each ride with a few seconds of approach and exit.
- **Review and sort.** Built-in player, 👍/👎 ratings, and athletes: assign attempts to people and the app learns to recognize them.

The interface is available in English and Russian (switch with 🌐 in the top-right corner). Free and open source ([AGPL-3.0](#license)), everything runs on your computer.

## Download

| Platform | File | |
|---|---|---|
| Windows 10/11 (x64) | Installer `FreestyleParser-setup-<version>.exe` | [Releases page](https://github.com/aershov/freestyleparser/releases/latest) |
| Windows 10/11 (x64), portable | `FreestyleParser-windows-x64.zip` | [Download](https://github.com/aershov/freestyleparser/releases/latest/download/FreestyleParser-windows-x64.zip) |
| macOS (Apple Silicon, M1 and newer) | `FreestyleParser-macos-arm64.dmg` | [Download](https://github.com/aershov/freestyleparser/releases/latest/download/FreestyleParser-macos-arm64.dmg) |
| Linux x64 (glibc ≥ 2.35, e.g. Ubuntu 22.04+) | `FreestyleParser-linux-x64` | [Download](https://github.com/aershov/freestyleparser/releases/latest/download/FreestyleParser-linux-x64) |

Everything is bundled (Python, the neural network models and ffmpeg), nothing else needs to be installed. Intel Macs are not supported by the ready-made build yet; you can [run from source](#running-from-source-for-developers).

### Windows: "Windows protected your PC"

The app is not code-signed, so Microsoft Defender SmartScreen may show a warning the first time you run the installer or `FreestyleParser.exe`. Click **More info → Run anyway**. The portable zip: unpack the whole folder and run `FreestyleParser.exe` inside it.

### macOS: "cannot be opened because the developer cannot be verified"

Open the `.dmg` and drag `FreestyleParser.app` onto the Applications shortcut next to it. The app is only ad-hoc signed, so Gatekeeper blocks the first launch. Either right-click the app → **Open** → confirm, or run once in Terminal:

```bash
xattr -cr /Applications/FreestyleParser.app
```

### Linux

```bash
chmod +x FreestyleParser-linux-x64
./FreestyleParser-linux-x64
```

## How it works in 5 steps

<!-- Screenshots live in docs/img/ (optimized PNG/JPG, under ~300 KB each).
     Commented lines are frames still to be captured. -->

1. **Pick a day folder and the videos.** Click 📅 to choose where clips will be saved, then **Select files** and pick the videos right on the memory card.
   <!-- ![Files selected from the memory card](docs/img/01-files.png) -->
2. **Outline the region of interest.** Mark a rectangle or a polygon around the spot where the tricks happen (double-click finishes a polygon). Only this zone is watched.
   <br><img src="docs/img/region-of-interest.jpg" alt="Region of interest drawn on a frame" width="420">
3. **Press Process.** The app scans keyframes only, so it is fast even from a slow card. Progress and time left are shown under the bar.
   <br><img src="docs/img/processing-settings.jpg" alt="Processing settings" width="420">
   <!-- ![Processing in progress](docs/img/03-processing.png) -->
4. **Watch your attempts.** Each attempt appears as a tile. Double-click opens the built-in player; rate rides with 👍/👎 and filter by rating.
   <br><img src="docs/img/player.jpg" alt="Built-in player" width="600">
5. **Sort by athlete.** Assign attempts to athletes on the Athletes tab. After a few confirmations the app starts recognizing them automatically.
   <!-- ![Attempts assigned to athletes](docs/img/05-athletes.png) -->

<!-- Demo GIF (10-15 s, from picking files to the first attempts):
![Demo](docs/img/demo.gif) -->

Full user guide: the **?** buttons in the app panels, or [docs/help.en.html](docs/help.en.html).

## Supported cameras and formats

Video files: `.MTS`, `.MP4`, `.AVI` (anything ffmpeg can read usually works). Slow-motion footage (48/96/192 fps recorded into a 24 fps container) is supported with the **Slow motion** setting.

Tested cameras:

<!-- TODO (owner): list the camera models and recording modes that have been tested. -->
- _To be filled in._

If your camera does not work, please [open an issue](https://github.com/aershov/freestyleparser/issues/new/choose) and attach `processing.log`.

## Privacy

Video processing happens entirely on your computer. Videos, frames, clips and athlete data are never uploaded anywhere.

What the app does and does not do over the network, checked in the code:

- The app itself makes no network requests. The neural network models are bundled.
- The YOLO library (Ultralytics) by default checks for an internet connection and sends anonymous usage statistics. FreestyleParser turns this off at startup (`YOLO_OFFLINE=True`), so the library stays offline as well.
- The app listens on `127.0.0.1:54321` (your own computer only) to prevent a second copy from starting. This port is not reachable from the network.
- Only the developer build scripts (`download_ffmpeg.py`) download anything: the ffmpeg binaries, at build time.

All data stays in the day folder you chose and in `~/.FreestyleParser/` (settings, logs, the athlete registry).

## Data files

Everything is saved in the day folder:

| File | Purpose |
|---|---|
| `processing.yaml` | Day settings: region of interest, processing parameters |
| `mapping.yaml` | Attempts assigned to athletes |
| `ratings.yaml` | Attempt ratings (👍/👎) |
| `NNNN.mp4` | Cut attempt clips |
| `NNNN.jpg` | Attempt thumbnails |
| `canvas.jpg` | Frame used for drawing the region of interest |
| `processing.log` | Processing log |

App-wide data lives in `~/.FreestyleParser/`: `settings.yaml`, `app.log`, `athlete_registry.npz`.

## Running from source (for developers)

Requires **Python 3.10–3.13** (CI builds with 3.12 on Windows/Linux and 3.13 on macOS) and Tk. On macOS use Homebrew Python with Tk 9: `brew install python@3.13 python-tk@3.13`.

```bash
python3 -m venv env
source env/bin/activate          # Windows: env\Scripts\activate
pip install -r requirements.txt
python download_ffmpeg.py        # ffmpeg/ffprobe into bin/ (or have them on PATH)
python app.py
```

Checks (CI runs the same on every pull request):

```bash
pip install -r requirements-dev.txt
python tools/check_locales.py   # ru/en translation keys
ruff check .
pytest -q
```

Build a standalone app: `python build.py` (PyInstaller). See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

FreestyleParser is free software under the [GNU AGPL-3.0](LICENSE): you may use, share and modify it for free, including commercially, as long as anyone who distributes a modified version (or offers it over a network) also publishes its source code under the same license. It bundles third-party components (Ultralytics YOLO, PyTorch, OpenCV, ffmpeg and others) under their own licenses, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Feedback

Bugs and ideas: [Issues](https://github.com/aershov/freestyleparser/issues/new/choose). Security problems: see [SECURITY.md](SECURITY.md).
