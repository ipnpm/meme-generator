#!/usr/bin/env python3
"""从 HF Space 删除表情图片（保留代码、字体、图标），把素材迁移到 Dataset。

设计要点：
  - Space 有 1GB 硬上限，超限后任何 commit 都会被拒（403 Storage limit reached）。
  - 所以必须先腾出空间：删除表情图片（约 1.3GB），保留体积小的字体和图标（约 85MB）。
  - 删除前逐个校验目标文件已存在于 Dataset，缺一个就整体中止，避免 Space 变空壳。
"""

import os
import sys

from huggingface_hub import HfApi

HF_SPACE = os.environ.get("HF_REPO", "donotthink/meme")
HF_DATASET = os.environ.get("HF_ASSETS_REPO", "donotthink/meme-assets")

# 表情图片目录前缀（这些搬到 Dataset）
MEME_PREFIXES = tuple(f"meme_generator/{d}/" for d in (
    "memes",
    "memes_jj",
    "memes_emoji",
    "memes_other",
    "memes_emoji_nsfw",
    "memes_tudou",
))

# 体积小、直接留在 Space 的目录（不删）
KEEP_PREFIXES = (
    "resources/fonts/",
    "meme_generator/resources/",
)

ASSET_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ttf", ".otf", ".ttc")
BATCH = 500


def list_files(api: HfApi, repo_id: str, repo_type: str) -> set[str]:
    from huggingface_hub.hf_api import RepoFile

    return {
        info.path
        for info in api.list_repo_tree(repo_id, repo_type=repo_type, recursive=True)
        if isinstance(info, RepoFile)
    }


def main() -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[error] 缺少 HF_TOKEN")
        return 1

    api = HfApi(token=token)

    print(f"[1/4] 读取 Space ({HF_SPACE}) 文件清单 ...", flush=True)
    space_files = list_files(api, HF_SPACE, "space")
    targets = {
        p
        for p in space_files
        if p.startswith(MEME_PREFIXES)
        and p.lower().endswith(ASSET_EXTS)
        and not p.startswith(KEEP_PREFIXES)
    }
    print(f"      Space 共 {len(space_files)} 个文件，待迁移表情图片 {len(targets)} 个", flush=True)

    if not targets:
        print("[done] Space 上没有需要清理的表情图片")
        return 0

    print(f"[2/4] 校验 Dataset ({HF_DATASET}) 已包含全部目标文件 ...", flush=True)
    ds_files = list_files(api, HF_DATASET, "dataset")
    missing = sorted(targets - ds_files)
    if missing:
        print(f"❌ Dataset 缺少 {len(missing)}/{len(targets)} 个文件，中止清理（Space 保持不变）：")
        for p in missing[:20]:
            print(f"   {p}")
        if len(missing) > 20:
            print(f"   ... 还有 {len(missing) - 20} 个")
        print("请先运行: python tools/sync_to_hf.py --skip-space")
        return 1
    print(f"      ✅ Dataset 已包含全部 {len(targets)} 个表情图片", flush=True)

    print(f"[3/4] 从 Space 删除 {len(targets)} 个表情图片 ...", flush=True)
    from huggingface_hub._commit_api import CommitOperationDelete

    items = sorted(targets)
    for i in range(0, len(items), BATCH):
        chunk = items[i : i + BATCH]
        ops = [CommitOperationDelete(path_in_repo=p) for p in chunk]
        api.create_commit(
            repo_id=HF_SPACE,
            repo_type="space",
            operations=ops,
            commit_message=f"迁移表情图片到 Dataset（{i + len(chunk)}/{len(items)}）",
        )
        print(f"      已删除 {i + len(chunk)}/{len(items)}", flush=True)

    print("[4/4] squash Space 历史，回收旧版本占用 ...", flush=True)
    try:
        api.super_squash_history(
            repo_id=HF_SPACE,
            repo_type="space",
            commit_message="squash: 表情图片迁移到 Dataset",
        )
        print("      ✅ 历史已 squash", flush=True)
    except Exception as e:
        print(f"      [warn] squash 失败（不影响使用）: {str(e)[:200]}", flush=True)

    print("\n[done] Space 已只保留代码 + 字体 + 图标（约 87MB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
