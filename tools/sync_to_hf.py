#!/usr/bin/env python3
"""把 meme-generator 同步到 HuggingFace（代码 → Space，素材 → Dataset）。

为什么这样拆：
  HF Space 有 1GB 存储硬上限，而全部表情图片 + 字体约 1.4GB，放不下。
  HF Dataset 没有这个硬上限（占用计入账户总配额），所以：
    - Space  只放代码 + 素材清单（几 MB）
    - Dataset 放图片和字体（1.4GB+）→ Space 启动时由 app.py 按清单拉取
  Space 上不保留素材文件本身，所以必须靠 assets_manifest.json 告诉 app.py
  该下载哪些文件（不能靠扫目录，目录里会是空的）。

同步内容：
  → Space:   meme_generator/**/*.py 等代码 + assets_manifest.json
  → Dataset: meme_generator/memes*/**/images/*、resources/fonts/*

用法：
  HF_TOKEN=hf_xxx python tools/sync_to_hf.py --dry-run     # 只看差异
  HF_TOKEN=hf_xxx python tools/sync_to_hf.py               # 实际同步
  HF_TOKEN=hf_xxx python tools/sync_to_hf.py --skip-space  # 只传素材（迁移用）
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

HF_SPACE = os.environ.get("HF_REPO", "donotthink/meme")
HF_DATASET = os.environ.get("HF_ASSETS_REPO", "donotthink/meme-assets")

MANIFEST_NAME = "assets_manifest.json"

MEME_DIRS = [
    "meme_generator/memes",
    "meme_generator/memes_jj",
    "meme_generator/memes_emoji",
    "meme_generator/memes_other",
    "meme_generator/memes_emoji_nsfw",
    "meme_generator/memes_tudou",
]

CODE_FILES = [
    "meme_generator/__init__.py",
    "meme_generator/app.py",
    "meme_generator/cli.py",
    "meme_generator/compat.py",
    "meme_generator/config.py",
    "meme_generator/dirs.py",
    "meme_generator/download.py",
    "meme_generator/exception.py",
    "meme_generator/log.py",
    "meme_generator/manager.py",
    "meme_generator/meme.py",
    "meme_generator/tags.py",
    "meme_generator/utils.py",
    "meme_generator/version.py",
    "meme_generator/resources/resource_list.json",
]

# 小体积资源（字体、UI 图标）直接放在 Space 里，不走 Dataset：
#   表情图片 1300MB → Dataset；字体 85MB + 图标 0.5MB → Space（总计约 87MB，远低于 1GB）
KEEP_IN_SPACE_DIRS = ["resources/fonts", "meme_generator/resources"]

ASSET_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ttf", ".otf", ".ttc"}
HF_ONLY_FILES = {
    "app.py",
    "README.md",
    "requirements.txt",
    "packages.txt",
    ".gitattributes",
    ".gitignore",
}
SKIP_NAMES = {"__pycache__", ".DS_Store", "README.md"}
TEXT_EXTS = {".py", ".md", ".json", ".toml", ".txt", ".yaml", ".yml", ".lock", ".cfg"}

# 单个 commit 的文件数上限（控制在 payload 安全范围内）
BATCH_SIZE = 800


def file_hashes(path: Path) -> tuple[str, str]:
    data = path.read_bytes()
    if path.suffix.lower() in TEXT_EXTS and b"\r\n" in data:
        data = data.replace(b"\r\n", b"\n")
    blob_sha1 = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    return blob_sha1, hashlib.sha256(data).hexdigest()


def collect_local(repo_root: Path) -> tuple[dict, dict]:
    """返回 (code, assets)，均为 {相对路径: (blob_sha1, sha256)}。"""
    code: dict[str, tuple[str, str]] = {}
    assets: dict[str, tuple[str, str]] = {}

    for rel_dir in MEME_DIRS:
        d = repo_root / rel_dir
        if not d.exists():
            print(f"[warn] 目录不存在，跳过: {rel_dir}")
            continue
        for p in d.rglob("*"):
            if not p.is_file() or any(part in SKIP_NAMES for part in p.parts):
                continue
            rel = p.relative_to(repo_root).as_posix()
            if p.suffix.lower() in ASSET_EXTS:
                assets[rel] = file_hashes(p)
            else:
                code[rel] = file_hashes(p)

    for rel_file in CODE_FILES:
        p = repo_root / rel_file
        if p.exists():
            code[rel_file] = file_hashes(p)

    # 字体和小图标体积很小，直接放 Space（不进 Dataset，避免启动时下载）
    for rel_dir in KEEP_IN_SPACE_DIRS:
        d = repo_root / rel_dir
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file():
                rel = p.relative_to(repo_root).as_posix()
                code[rel] = file_hashes(p)

    return code, assets


def write_manifest(repo_root: Path, assets: dict) -> Path:
    """生成素材清单，供 Space 启动时按清单下载。"""
    manifest = {
        "version": 1,
        "dataset": HF_DATASET,
        "count": len(assets),
        "files": sorted(assets.keys()),
    }
    out = repo_root / MANIFEST_NAME
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    return out


def collect_remote(api: HfApi, repo_id: str, repo_type: str) -> dict[str, tuple[str, str]]:
    from huggingface_hub.hf_api import RepoFile

    result: dict[str, tuple[str, str]] = {}
    for info in api.list_repo_tree(repo_id, repo_type=repo_type, recursive=True):
        if not isinstance(info, RepoFile):
            continue
        if repo_type == "space" and info.path in HF_ONLY_FILES:
            continue
        if info.lfs:
            result[info.path] = ("sha256", info.lfs.sha256)
        elif info.xet_hash:
            result[info.path] = ("sha256", info.xet_hash)
        else:
            result[info.path] = ("sha1", info.blob_id)
    return result


def matches(remote: tuple[str, str], local: tuple[str, str]) -> bool:
    kind, oid = remote
    return oid == (local[1] if kind == "sha256" else local[0])


def commit_batched(
    api: HfApi,
    repo_id: str,
    repo_type: str,
    repo_root: Path,
    to_upload: list[str],
    to_delete: list[str],
    label: str,
) -> bool:
    """分批提交，避免单次 commit 过大或触发 payload 限制。"""
    from huggingface_hub._commit_api import CommitOperationAdd, CommitOperationDelete

    total = len(to_upload) + len(to_delete)
    done = 0

    # 先删除（数量通常少）
    for i in range(0, len(to_delete), BATCH_SIZE):
        chunk = to_delete[i : i + BATCH_SIZE]
        ops = [CommitOperationDelete(path_in_repo=p) for p in chunk]
        for attempt in range(3):
            try:
                api.create_commit(
                    repo_id=repo_id,
                    repo_type=repo_type,
                    operations=ops,
                    commit_message=f"sync {label}: delete {len(chunk)}",
                )
                break
            except Exception as e:
                print(f"      [del retry {attempt + 1}/3] {str(e)[:200]}", flush=True)
                if "storage limit" in str(e).lower():
                    return False
                time.sleep(10 * (attempt + 1))
        else:
            return False
        done += len(chunk)
        print(f"      [{label}] 删除 {done}/{total}", flush=True)

    # 再上传
    for i in range(0, len(to_upload), BATCH_SIZE):
        chunk = to_upload[i : i + BATCH_SIZE]
        ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=repo_root / p) for p in chunk]
        info = None
        for attempt in range(3):
            try:
                info = api.create_commit(
                    repo_id=repo_id,
                    repo_type=repo_type,
                    operations=ops,
                    commit_message=f"sync {label}: upload {i + len(chunk)}/{len(to_upload)}",
                )
                break
            except Exception as e:
                err = str(e)
                print(f"      [up retry {attempt + 1}/3] {err[:200]}", flush=True)
                if "429" in err or "rate limit" in err.lower():
                    print("      [wait] 限流，等待 5 分钟 ...", flush=True)
                    time.sleep(300)
                elif "storage limit" in err.lower():
                    print("      ❌ 存储超限", flush=True)
                    return False
                else:
                    time.sleep(10 * (attempt + 1))
        else:
            return False
        done += len(chunk)
        url = getattr(info, "commit_url", "")
        print(f"      [{label}] 上传 {done}/{total} {url}", flush=True)

    return True


def sync_target(
    api: HfApi,
    repo_id: str,
    repo_type: str,
    repo_root: Path,
    local: dict[str, tuple[str, str]],
    label: str,
    dry_run: bool,
    protect_asset_prefixes: tuple[str, ...] = (),
) -> bool:
    print(f"\n[{label}] 本地 {len(local)} 个文件，读取远端清单 ...", flush=True)
    remote = collect_remote(api, repo_id, repo_type)
    print(f"[{label}] 远端 {len(remote)} 个文件", flush=True)

    to_upload = sorted(p for p, h in local.items() if p not in remote or not matches(remote[p], h))
    # 不在本地、且不属于受保护远端素材的文件才删除。
    # Space 上的表情图片由 clean_space_assets.py 在校验 Dataset 完整性后统一清理，
    # 普通同步不删这些图片；但会删除已从仓库移除的表情代码，避免 Space 继续加载陈旧表情。
    to_delete = sorted(
        p
        for p in remote
        if p not in local
        and not (
            p.startswith(protect_asset_prefixes)
            and Path(p).suffix.lower() in ASSET_EXTS
        )
    )
    print(f"[{label}] 差异: 上传 {len(to_upload)}，删除 {len(to_delete)}", flush=True)

    if not to_upload and not to_delete:
        print(f"[{label}] 已是最新", flush=True)
        return True

    if dry_run:
        for p in to_upload[:20]:
            print(f"  + {p}")
        if len(to_upload) > 20:
            print(f"  ... 还有 {len(to_upload) - 20} 个")
        for p in to_delete[:10]:
            print(f"  - {p}")
        if len(to_delete) > 10:
            print(f"  ... 还有 {len(to_delete) - 10} 个")
        return True

    return commit_batched(api, repo_id, repo_type, repo_root, to_upload, to_delete, label)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-space", action="store_true")
    parser.add_argument("--skip-assets", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token and not args.dry_run:
        print("[error] 缺少 HF_TOKEN 环境变量")
        return 1

    repo_root = Path(__file__).resolve().parent.parent
    print(f"[info] 本地仓库: {repo_root}")
    print(f"[info] Space:   {HF_SPACE}   (代码 + 素材清单)")
    print(f"[info] Dataset: {HF_DATASET} (图片和字体)")

    api = HfApi(token=token)

    code, assets = collect_local(repo_root)
    print(f"[info] 本地代码 {len(code)} 个，素材 {len(assets)} 个")

    # 生成素材清单（上传到 Space 根目录，供 app.py 使用）
    manifest = write_manifest(repo_root, assets)
    code[MANIFEST_NAME] = file_hashes(manifest)
    print(f"[info] 已生成 {MANIFEST_NAME}（{len(assets)} 项）")

    if not args.skip_assets and not args.dry_run:
        from huggingface_hub import create_repo

        try:
            create_repo(HF_DATASET, repo_type="dataset", token=token, exist_ok=True, private=False)
            print(f"[info] Dataset 仓库就绪: {HF_DATASET}")
        except Exception as e:
            print(f"[warn] 创建 Dataset 失败（若已存在可忽略）: {str(e)[:200]}")

    ok_space = True
    ok_assets = True
    # 顺序很重要：必须先传 Dataset（图片），再传 Space（代码 + 清单）。
    # 原因：Space 里旧的表情图片已被删除，如果先传清单，Space 会在图片就位前
    # 被触发重建，启动时下载不全，导致短暂不可用。先保证 Dataset 完整，再更新清单。
    if not args.skip_assets:
        ok_assets = sync_target(api, HF_DATASET, "dataset", repo_root, assets, "dataset", args.dry_run)
    if not args.skip_space:
        ok_space = sync_target(
            api,
            HF_SPACE,
            "space",
            repo_root,
            code,
            "space",
            args.dry_run,
            protect_asset_prefixes=tuple(MEME_DIRS),
        )

    if args.dry_run:
        print("\n[dry-run] 未做任何修改")
        return 0

    print("\n[done]" if (ok_space and ok_assets) else "\n[warn] 有失败项，见上方日志")
    return 0 if (ok_space and ok_assets) else 1


if __name__ == "__main__":
    sys.exit(main())
