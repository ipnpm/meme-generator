#!/usr/bin/env python3
"""生成并上传素材清单（assets_manifest.json）到 HF Space。

Space 启动时由 app.py 读取这份清单，按清单从 Dataset 下载图片。
因为 Space 上不保留图片文件，不能靠扫描目录推断需要哪些文件。
"""

import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

HF_SPACE = os.environ.get("HF_REPO", "donotthink/meme")
HF_DATASET = os.environ.get("HF_ASSETS_REPO", "donotthink/meme-assets")

MEME_DIRS = [
    "meme_generator/memes",
    "meme_generator/memes_jj",
    "meme_generator/memes_emoji",
    "meme_generator/memes_other",
    "meme_generator/memes_emoji_nsfw",
    "meme_generator/memes_tudou",
]
ASSET_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ttf", ".otf", ".ttc")


def main() -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[error] 缺少 HF_TOKEN")
        return 1

    repo_root = Path(__file__).resolve().parent.parent
    files: list[str] = []
    for rel_dir in MEME_DIRS:
        d = repo_root / rel_dir
        if not d.is_dir():
            print(f"[warn] 目录不存在: {rel_dir}")
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in ASSET_EXTS:
                files.append(p.relative_to(repo_root).as_posix())

    files.sort()
    manifest = {
        "version": 1,
        "dataset": HF_DATASET,
        "count": len(files),
        "files": files,
    }
    local = repo_root / "assets_manifest.json"
    local.write_text(json.dumps(manifest, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print(f"[info] 生成清单：{len(files)} 项，{local.stat().st_size / 1024:.0f} KB")

    api = HfApi(token=token)
    info = api.upload_file(
        path_or_fileobj=str(local),
        path_in_repo="assets_manifest.json",
        repo_id=HF_SPACE,
        repo_type="space",
        commit_message=f"清单: {len(files)} 个表情图片",
    )
    print(f"✅ 已上传清单到 Space: {getattr(info, 'commit_url', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
