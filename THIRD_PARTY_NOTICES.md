# Third-party notices

FreestyleParser's ready-made builds (Windows installer and zip, macOS DMG, Linux binary) bundle the third-party software and model files listed below. Each component remains under its own license; the license texts are included in the components themselves or available at the linked sources. FreestyleParser's own license is in [LICENSE](LICENSE).

Versions are the ones pinned in [`requirements.txt`](requirements.txt) and [`.github/workflows/build.yml`](.github/workflows/build.yml).

## Neural network models (folder `models/`)

| File | What it is | License | Source |
|---|---|---|---|
| `yolo11s-seg.pt` | Ultralytics YOLO11 segmentation model (detects people and boats) | AGPL-3.0 (Ultralytics also offers an Enterprise license) | <https://github.com/ultralytics/ultralytics>, <https://www.ultralytics.com/license> |
| `osnet_x1_0_combineall.pth`, `osnet_ain_x1_0_msmt17.pth` | OSNet person re-identification weights (athlete recognition) | Code: MIT (Torchreid). The weights were trained on public re-identification datasets such as MSMT17, whose terms allow non-commercial research use | <https://github.com/KaiyangZhou/deep-person-reid> (model zoo) |

## ffmpeg and ffprobe (folder `bin/`)

The builds call `ffmpeg` and `ffprobe` as separate programs (they are not linked into FreestyleParser). FFmpeg is a trademark of Fabrice Bellard, originator of the FFmpeg project.

| Platform | Build | License | Corresponding source |
|---|---|---|---|
| Windows x64, Linux x64 | [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds), variant `gpl` (`--enable-gpl --enable-version3`), branch `master`, downloaded by [`download_ffmpeg.py`](download_ffmpeg.py) at build time | GPL-3.0-or-later | FFmpeg: <https://git.ffmpeg.org/ffmpeg.git>; build scripts and the exact library versions: <https://github.com/BtbN/FFmpeg-Builds> |
| macOS arm64 | [eugeneware/ffmpeg-static](https://github.com/eugeneware/ffmpeg-static) release `b6.1.1` (originally built by [osxexperts.net](https://osxexperts.net/)), FFmpeg 6.1.1 | GPL-3.0-or-later (built with `--enable-gpl --enable-version3`; the build also sets `--enable-nonfree`, see the note below) | FFmpeg 6.1.1: <https://ffmpeg.org/releases/ffmpeg-6.1.1.tar.xz> |

> **Note on the macOS build.** The macOS ffmpeg binary was configured with `--enable-nonfree`, which FFmpeg marks as not redistributable, even though no non-free library appears in its configuration. It is planned to be replaced with a plain GPL build.

Run `ffmpeg -version` / `ffmpeg -L` with the bundled binary to see its exact configuration and license.

## Python packages

| Package | Version | License |
|---|---|---|
| [ultralytics](https://github.com/ultralytics/ultralytics) | 8.3.146 | AGPL-3.0 |
| [torch](https://pytorch.org) (CPU build) | 2.7.0 | BSD-3-Clause |
| [torchvision](https://github.com/pytorch/vision) | 0.22.0 | BSD-3-Clause |
| [torchreid](https://github.com/KaiyangZhou/deep-person-reid) | 0.2.5 | MIT |
| [supervision](https://github.com/roboflow/supervision) | 0.25.1 | MIT |
| [lap](https://github.com/gatagat/lap) | 0.5.12 | BSD-2-Clause |
| [opencv-python](https://github.com/opencv/opencv-python) | 4.11.0.86 | Apache-2.0 (MIT for the packaging; the wheel bundles its own LGPL FFmpeg libraries) |
| [numpy](https://numpy.org) | 2.2.6 | BSD-3-Clause |
| [scipy](https://scipy.org) | 1.15.3 | BSD-3-Clause |
| [scikit-learn](https://scikit-learn.org) | 1.7.0 | BSD-3-Clause |
| [pandas](https://pandas.pydata.org) | 2.2.3 | BSD-3-Clause |
| [matplotlib](https://matplotlib.org) | 3.10.3 | Matplotlib License (PSF-based) |
| [Pillow](https://python-pillow.org) | 11.2.1 | MIT-CMU (HPND) |
| [PyYAML](https://pyyaml.org) | 6.0.2 | MIT |
| [requests](https://requests.readthedocs.io) | 2.32.3 | Apache-2.0 |
| [gdown](https://github.com/wkentaro/gdown) | 6.4.0 | MIT |
| [tensorboard](https://github.com/tensorflow/tensorboard) | 2.21.0 | Apache-2.0 |
| [sympy](https://www.sympy.org) | 1.14.0 | BSD-3-Clause |
| [networkx](https://networkx.org) | 3.4.2 | BSD-3-Clause |
| Other transitive dependencies (see `requirements.txt`) | | Permissive licenses (MIT, BSD, Apache-2.0, PSF) |

## Runtime and packaging

| Component | License |
|---|---|
| [Python](https://www.python.org) | PSF License |
| Tcl/Tk (tkinter) | Tcl/Tk License (BSD-style) |
| [PyInstaller](https://pyinstaller.org) bootloader | GPL-2.0 with the bootloader exception (allows bundling applications under any license) |
| [Inno Setup](https://jrsoftware.org/isinfo.php) (Windows installer) | Inno Setup License (permissive) |

This list is provided for information and is not legal advice. If you notice a missing or incorrect entry, please [open an issue](https://github.com/aershov/freestyleparser/issues).
