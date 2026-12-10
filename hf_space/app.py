"""HF Space 入口。

架构说明：
  - 本 Space 只存代码 + assets_manifest.json（几 MB），不存表情图片和字体。
  - 所有素材放在配套的 HF Dataset 仓库（默认 donotthink/meme-assets），
    该仓库没有 1GB 硬上限，占用计入账户总配额。
  - 启动时只读取清单，不下载素材；某个表情第一次被调用时，才按需下载
    它自己的图片并缓存到本地。这样启动只需几秒，也不会因为一次性发起
    上万次下载请求被 HF 限流或超时。
"""

import asyncio
import functools
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

DEFAULT_ASSETS_REPO = os.environ.get("ASSETS_REPO", "donotthink/meme-assets")
MANIFEST_PATH = Path("assets_manifest.json")

FONT_EXTS = (".ttf", ".otf", ".ttc")
DOWNLOAD_WORKERS = 8
MAX_PARALLEL_DOWNLOADS = 16
DOWNLOAD_ATTEMPTS = 5

_download_semaphore = threading.Semaphore(MAX_PARALLEL_DOWNLOADS)
_dir_locks: dict[str, threading.Lock] = {}
_dir_locks_guard = threading.Lock()
_ready_dirs: set[str] = set()

_ASSETS_REPO = DEFAULT_ASSETS_REPO
_MANIFEST_FILES: list[str] = []
_MANIFEST_BY_DIR: dict[str, list[str]] = {}
_MANIFEST_SET: set[str] = set()


def _looks_valid(data: bytes) -> bool:
    """判断文件头是否像真实的图片或字体（排除 LFS/Xet 指针文件）。"""
    if len(data) < 12:
        return False
    # 图片
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return True
    if data[:3] == b"\xff\xd8\xff":
        return True
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return True
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return True
    if data[:2] == b"BM":
        return True
    # 字体（ttf/otf/ttc）
    if data[:4] in (b"\x00\x01\x00\x00", b"OTTO", b"ttcf", b"true"):
        return True
    return False


def _load_manifest() -> tuple[str, list[str], dict[str, list[str]]]:
    """读取清单并按表情目录建立索引；启动时不下载任何素材。"""
    if not MANIFEST_PATH.exists():
        print("[assets] 未找到 assets_manifest.json，跳过按需下载", flush=True)
        return DEFAULT_ASSETS_REPO, [], {}

    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[assets] 清单解析失败: {e}", flush=True)
        return DEFAULT_ASSETS_REPO, [], {}

    repo = data.get("dataset") or DEFAULT_ASSETS_REPO
    files: list[str] = data.get("files") or []
    by_dir: dict[str, list[str]] = {}
    for rel in files:
        parts = rel.split("/")
        if len(parts) >= 4 and parts[0] == "meme_generator":
            by_dir.setdefault("/".join(parts[:3]), []).append(rel)

    print(
        f"[assets] 清单: {len(files)} 个文件，{len(by_dir)} 个素材目录，来自 {repo}",
        flush=True,
    )
    return repo, files, by_dir


def _file_ok(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return _looks_valid(f.read(16))
    except OSError:
        return False


def _download_one(rel_path: str, dest: Path, repo: str) -> None:
    """下载单个素材；失败按退避重试，最终失败抛出 RuntimeError。"""
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{quote(rel_path, safe='/')}"
    last_error: Exception | None = None

    for attempt in range(DOWNLOAD_ATTEMPTS):
        delay = min(30.0, 2.0**attempt)
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "meme-space/1.0"}
            )
            with _download_semaphore:
                with urllib.request.urlopen(request, timeout=60) as response:
                    data = response.read()

            if not data:
                raise ValueError("empty response")
            if not _looks_valid(data[:16]):
                raise ValueError("not an image/font (LFS pointer or error page?)")

            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_name(dest.name + ".part")
            temp.write_bytes(data)
            os.replace(temp, dest)
            return
        except urllib.error.HTTPError as e:
            last_error = e
            if e.code == 404:
                break
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if retry_after and retry_after.isdigit():
                delay = float(retry_after)
        except Exception as e:
            last_error = e

        if attempt + 1 < DOWNLOAD_ATTEMPTS:
            time.sleep(delay + random.random())

    raise RuntimeError(f"下载失败: {rel_path}: {last_error}")


def _ensure_assets(prefix: str) -> None:
    """确保某个表情目录的素材已下载到本地（同一目录只下载一次）。"""
    if prefix in _ready_dirs:
        return

    with _dir_locks_guard:
        lock = _dir_locks.setdefault(prefix, threading.Lock())

    with lock:
        if prefix in _ready_dirs:
            return

        todo = [
            rel
            for rel in _MANIFEST_BY_DIR.get(prefix, [])
            if not _file_ok(Path(rel))
        ]
        if todo:
            print(f"[assets] 下载 {prefix}（{len(todo)} 个文件）", flush=True)
            with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as executor:
                futures = [
                    executor.submit(_download_one, rel, Path(rel), _ASSETS_REPO)
                    for rel in todo
                ]
                for future in futures:
                    future.result()

        _ready_dirs.add(prefix)


def _meme_prefix(meme) -> str | None:
    """根据表情函数的源文件定位它的素材目录。"""
    globals_dict = getattr(meme.function, "__globals__", {})
    module_file = globals_dict.get("__file__")
    if module_file:
        try:
            rel = Path(module_file).resolve().relative_to(Path.cwd().resolve())
            return rel.parent.as_posix()
        except (OSError, ValueError):
            pass

    matches = [p for p in _MANIFEST_BY_DIR if p.rsplit("/", 1)[-1] == meme.key]
    return matches[0] if len(matches) == 1 else None


def _missing_manifest_path(error: FileNotFoundError) -> str | None:
    filename = error.filename
    if not filename:
        return None
    try:
        rel = Path(filename).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except (OSError, ValueError):
        return None
    return rel if rel in _MANIFEST_SET else None


def _wrap_meme(meme) -> None:
    """给表情函数包一层：第一次调用时先下载该表情自己的素材。"""
    prefix = _meme_prefix(meme)
    if prefix is None:
        print(f"[assets] 无法定位 {meme.key} 的素材目录，跳过按需下载", flush=True)
        return
    if prefix not in _MANIFEST_BY_DIR:
        return  # 纯文字表情，没有素材

    original = meme.function

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        _ensure_assets(prefix)
        try:
            return original(*args, **kwargs)
        except FileNotFoundError as e:
            # 少数表情会引用自己目录之外的文件；按清单补下载后重试一次
            missing = _missing_manifest_path(e)
            if missing is None:
                raise
            _download_one(missing, Path(missing), _ASSETS_REPO)
            return original(*args, **kwargs)

    meme.function = wrapper


def _retry_failed_imports() -> None:
    """导入阶段真正失败的表情模块，补下载素材后重新导入。

    不能用表情 key 判断：目录名和 key 不一定相同，重复 key 也会被
    add_meme 跳过，按 key 判断会把它们误当成导入失败。模块是否导入成功
    以 sys.modules 为准。
    """
    missing = [
        prefix
        for prefix in _MANIFEST_BY_DIR
        if prefix.replace("/", ".") not in sys.modules
        and (Path(prefix) / "__init__.py").exists()
    ]
    if not missing:
        return

    print(f"[assets] {len(missing)} 个表情模块导入失败，补齐素材后重试", flush=True)
    for prefix in missing:
        try:
            _ensure_assets(prefix)
        except Exception as e:
            print(f"[assets] 下载 {prefix} 失败: {e}", flush=True)
            continue
        load_meme(prefix.replace("/", "."))

    still_missing = [
        prefix for prefix in missing if prefix.replace("/", ".") not in sys.modules
    ]
    if still_missing:
        print(f"[assets] 仍有 {len(still_missing)} 个表情模块无法导入", flush=True)


_ASSETS_REPO, _MANIFEST_FILES, _MANIFEST_BY_DIR = _load_manifest()
_MANIFEST_SET = set(_MANIFEST_FILES)

import meme_generator  # noqa: E402,F401  触发 meme_generator/__init__.py 的全量导入
from meme_generator.manager import get_memes, load_meme  # noqa: E402

_retry_failed_imports()

for _meme in get_memes():
    _wrap_meme(_meme)

from meme_generator.app import app, register_routers  # noqa: E402

# ---- 注册字体 ----
_font_src = Path("resources/fonts")
_font_dst = Path.home() / ".fonts"
if _font_src.exists():
    _font_dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for _f in _font_src.iterdir():
        if _f.is_file() and _f.suffix.lower() in FONT_EXTS:
            shutil.copy2(_f, _font_dst / _f.name)
            copied += 1
    print(f"[fonts] 注册 {copied} 个字体", flush=True)
    subprocess.run(["fc-cache", "-fv"], capture_output=True)

# ---- ZeroGPU 兼容层：必须有 @spaces.GPU 装饰的函数并实际调用，否则 ZeroGPU 会停止应用 ----
try:
    import spaces

    @spaces.GPU
    def _zero_gpu_warmup():
        """占位函数，让 ZeroGPU 检测到 GPU 函数调用。实际不使用 GPU。"""
        return "warmup-ok"

    try:
        _r = _zero_gpu_warmup()
        if asyncio.iscoroutine(_r):
            asyncio.run(_r)
        print("[zero-gpu] warmup done", flush=True)
    except Exception as _e:
        print(f"[zero-gpu] warmup skipped: {_e}", flush=True)
except ImportError:
    print("[zero-gpu] spaces 库不可用，跳过（非 ZeroGPU 环境正常）", flush=True)

# ---- 启动 meme_generator 原生 FastAPI ----
import uvicorn  # noqa: E402

register_routers()

print("[meme] API server starting on 0.0.0.0:7860", flush=True)
print("[meme] endpoints: /memes/keys, /memes/{key}/, /memes/{key}/info, /docs", flush=True)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
