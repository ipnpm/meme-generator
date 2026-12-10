#!/usr/bin/env python3
"""从 HF Space 删除所有图片和字体，只保留代码（素材已迁移到 Dataset）。

Space 有 1GB 硬上限，删除素材后占用降到几 MB。
删除前会先确认素材已在 Dataset 上存在，避免误删导致 Space 不可用。
"""

import os
import sys

from huggingface_hub import HfApi

HF_SPACE = os.environ.get("HF_REPO", "donotthink/meme")
HF_DATASET = os.environ.get("HF_ASSETS_REPO", "donotthink/meme-assets")

ASSET_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ttf", ".otf", ".ttc")

# 不能删的素材（Space 运行必需，且很小）
KEEP_PREFIXES = ()


def list_files(api: HfApi, repo_id: str, repo_type: str) -> set[str]:
    from huggingface_hub.hf_api import RepoFile

    out = set()
    for info in api.list_repo_tree(repo_id, repo_type=repo_type, recursive=True):
        if isinstance(info, RepoFile):
            out.add(info.path)
    return out


def main() -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[error] 缺少 HF_TOKEN")
        return 1

    api = HfApi(token=token)

    print(f"[1/4] 读取 Space ({HF_SPACE}) 文件清单 ...")
    space_files = list_files(api, HF_SPACE, "space")
    space_assets = {
        p for p in space_files if p.lower().endswith(ASSET_EXTS) and not p.startswith(KEEP_PREFIXES)
    }
    print(f"      Space 共 {len(space_files)} 个文件，其中素材 {len(space_assets)} 个")

    if not space_assets:
        print("[done] Space 上没有需要清理的素材")
        return 0

    print(f"[2/4] 校验 Dataset ({HF_DATASET}) 已包含这些素材 ...")
    ds_files = list_files(api, HF_DATASET, "dataset")
    missing = sorted(space_assets - ds_files)
    if missing:
        print(f"❌ Dataset 缺少 {len(missing)} 个文件，为安全起见中止清理：")
        for p in missing[:20]:
            print(f"   {p}")
        if len(missing) > 20:
            print(f"   ... 还有 {len(missing) - 20} 个")
        print("请先运行 sync_to_hf.py --skip-space 把素材传上去")
        return 1
    print(f"      ✅ Dataset 已包含全部 {len(space_assets)} 个素材")

    print(f"[3/4] 从 Space 删除 {len(space_assets)} 个素材（分批，每批 500）...")
    from huggingface_hub._commit_api import CommitOperationDelete

    items = sorted(space_assets)
    batch = 500
    for i in range(0, len(items), batch):
        chunk = items[i : i + batch]
        ops = [CommitOperationDelete(path_in_repo=p) for p in chunk]
        api.create_commit(
            repo_id=HF_SPACE,
            repo_type="space",
            operations=ops,
            commit_message=f"迁移素材到 Dataset（{i + len(chunk)}/{len(items)}）",
        )
        print(f"      已删除 {i + len(chunk)}/{len(items)}")

    print("[4/4] 尝试 squash Space 历史以回收旧版本占用 ...")
    try:
        api.super_squash_history(
            repo_id=HF_SPACE,
            repo_type="space",
            commit_message="squash: 素材迁移到 Dataset 后清理历史",
        )
        print("      ✅ 历史已 squash")
    except Exception as e:
        print(f"      [warn] squash 失败（不影响使用，可稍后手动重试）: {str(e)[:200]}")

    print("\n[done] Space 素材清理完成，现在的 Space 只保留代码")
    return 0


if __name__ == "__main__":
    sys.exit(main())
