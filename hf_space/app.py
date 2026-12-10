"""HF Space 入口。

架构说明：
  - 本 Space 只存代码 + assets_manifest.json（几 MB），不存表情图片和字体。
  - 所有素材放在配套的 HF Dataset 仓库（默认 donotthink/meme-assets），
    该仓库没有 1GB 硬上限，占用计入账户总配额。
  - 启动时按 assets_manifest.json 的清单从 Dataset 下载素材，然后加载表情、启动 FastAPI。

为什么不扫描目录：
  Space 上的素材目录是空的（素材都删掉了），扫描目录找不出需要哪些文件，
  必须依赖清单。
"""

import asyncio
import json
import os
import shutil
import subprocess
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEFAULT_ASSETS_REPO = os.environ.get("ASSETS_REPO", "donotthink/meme-assets")
MANIFEST_PATH = Path("assets_manifest.json")

IMG_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")
FONT_EXTS = (".ttf", ".otf", ".ttc")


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


def _load_manifest() -> tuple[str, list[str]]:
    """返回 (dataset_repo, files)。清单缺失时返回空列表。"""
    if not MANIFEST_PATH.exists():
        print("[assets] 未找到 assets_manifest.json，跳过素材下载", flush=True)
        return DEFAULT_ASSETS_REPO, []
    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        repo = data.get("dataset") or DEFAULT_ASSETS_REPO
        files = data.get("files") or []
        print(f"[assets] 清单: {len(files)} 个文件，来自 {repo}", flush=True)
        return repo, files
    except Exception as e:
        print(f"[assets] 清单解析失败: {e}", flush=True)
        return DEFAULT_ASSETS_REPO, []


def _download_one(rel_path: str, dest: Path, repo: str) -> bool:
    """从 Dataset 下载单个文件，失败重试。"""
    # 必须对路径做 URL 编码：中文目录名（如 doro臭美）不编码会导致
    # urllib 抛 UnicodeEncodeError('ascii' codec can't encode...)
    safe_path = urllib.parse.quote(rel_path, safe="/")
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{safe_path}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if not data:
                raise ValueError("empty response")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return True
        except Exception as e:
            if attempt == 3:
                return False
            import time

            time.sleep(1 + attempt * 2)
    return False


def materialize_assets():
    """按清单从 Dataset 拉取素材到本地。"""
    repo, files = _load_manifest()
    if not files:
        return

    todo = []
    for rel in files:
        p = Path(rel)
        if p.exists():
            try:
                if _looks_valid(p.read_bytes()[:16]):
                    continue
            except Exception:
                pass
        todo.append(rel)

    print(f"[assets] 需下载 {len(todo)}/{len(files)} 个", flush=True)
    if not todo:
        return

    ok = fail = 0
    failed = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        futures = {ex.submit(_download_one, rel, Path(rel), repo): rel for rel in todo}
        for fut in as_completed(futures):
            rel = futures[fut]
            if fut.result():
                ok += 1
            else:
                fail += 1
                failed.append(rel)
            done = ok + fail
            if done % 500 == 0:
                print(f"[assets] 进度 {done}/{len(todo)}（失败 {fail}）", flush=True)

    print(f"[assets] 完成：成功 {ok}，失败 {fail}", flush=True)
    if failed:
        for rel in failed[:20]:
            print(f"[assets] 失败: {rel}", flush=True)
        if len(failed) > 20:
            print(f"[assets] ... 还有 {len(failed) - 20} 个", flush=True)


materialize_assets()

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
import uvicorn

from meme_generator.app import app, register_routers

register_routers()

print("[meme] API server starting on 0.0.0.0:7860", flush=True)
print("[meme] endpoints: /memes/keys, /memes/{key}/, /memes/{key}/info, /docs", flush=True)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
