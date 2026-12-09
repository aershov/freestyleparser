import hashlib
import os
import platform
import requests
import zipfile
import tarfile
import shutil

def download_file(url, filename):
    """Скачивает файл по URL"""
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    with open(filename, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

# macOS: id сборки на ffmpeg.martin-riedl.de и sha256 zip-архивов
# (файлы *.zip.sha256 рядом с архивами на сайте)
MACOS_FFMPEG = {
    'arm64': ('1795207104_9.1', {
        'ffmpeg': '1f66e9a690a7f1c9e60b012379f8869c11818d1797f45b21dbb2f2564ba61ae1',
        'ffprobe': '6ef2df5f575042923a28537ab37adf936f28bf3e7b85de23a1447ed447ec1dbd',
    }),
    'amd64': ('1795212433_9.1', {
        'ffmpeg': '35b3d82cccc2c1d644d49d15f5e57eb913a08ef68f798042c90eecec62c51f1e',
        'ffprobe': '41ca7b7cba7992e33f1da3f1bf54db8ec103a4d387b1bfac3162062e8b1074ad',
    }),
}


def sha256_of(filename):
    h = hashlib.sha256()
    with open(filename, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download_ffmpeg():
    """Скачивает ffmpeg и ffprobe для текущей платформы"""
    system = platform.system()
    machine = platform.machine()
    
    # Создаем директорию для бинарных файлов
    bin_dir = 'bin'
    os.makedirs(bin_dir, exist_ok=True)
    
    if system == 'Darwin':
        # Статические сборки Martin Riedl (FFmpeg 9.1, GPL v3, без
        # --enable-nonfree). Прежняя eugeneware/ffmpeg-static b6.1.1 была
        # собрана с --enable-nonfree - такой бинарник FFmpeg считает
        # нераспространяемым. Сборка пиннится по id + sha256 архива.
        arch = 'arm64' if machine == 'arm64' else 'amd64'
        build_id, sums = MACOS_FFMPEG[arch]
        base = f'https://ffmpeg.martin-riedl.de/download/macos/{arch}/{build_id}'
        for name in ('ffmpeg', 'ffprobe'):
            zip_file = f'{name}.zip'
            download_file(f'{base}/{zip_file}', zip_file)
            digest = sha256_of(zip_file)
            if digest != sums[name]:
                raise SystemExit(f'{zip_file}: sha256 {digest} != {sums[name]}')
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extract(name, bin_dir)
            os.remove(zip_file)
            os.chmod(os.path.join(bin_dir, name), 0o755)

    elif system == 'Windows':
        # Для Windows
        url = 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip'
        
        # Скачиваем архив
        zip_file = 'ffmpeg.zip'
        download_file(url, zip_file)
        
        # Распаковываем
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall('temp')
        
        # Копируем нужные файлы
        shutil.copy2('temp/ffmpeg-master-latest-win64-gpl/bin/ffmpeg.exe', bin_dir)
        shutil.copy2('temp/ffmpeg-master-latest-win64-gpl/bin/ffprobe.exe', bin_dir)
        
        # Удаляем временные файлы
        shutil.rmtree('temp')
        os.remove(zip_file)
    
    elif system == 'Linux':
        # Статические сборки BtbN - работают на любом x86_64 Linux без установки ffmpeg
        url = 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz'

        # Скачиваем архив
        tar_file = 'ffmpeg.tar.xz'
        download_file(url, tar_file)

        # Распаковываем
        with tarfile.open(tar_file, 'r:xz') as tar_ref:
            tar_ref.extractall('temp')

        # Копируем нужные файлы
        shutil.copy2('temp/ffmpeg-master-latest-linux64-gpl/bin/ffmpeg', bin_dir)
        shutil.copy2('temp/ffmpeg-master-latest-linux64-gpl/bin/ffprobe', bin_dir)

        # Делаем файлы исполняемыми (PyInstaller сохраняет права при упаковке
        # и восстановлении onefile-бандла)
        os.chmod(os.path.join(bin_dir, 'ffmpeg'), 0o755)
        os.chmod(os.path.join(bin_dir, 'ffprobe'), 0o755)

        # Удаляем временные файлы
        shutil.rmtree('temp')
        os.remove(tar_file)

    print("FFmpeg и FFprobe успешно скачаны в папку 'bin'")

if __name__ == '__main__':
    download_ffmpeg() 