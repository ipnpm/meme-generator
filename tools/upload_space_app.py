#!/usr/bin/env python3
"""把新的 app.py（从 Dataset 拉素材的版本）上传到 HF Space。

Space 的 app.py 是 HF 专有文件，不在 Git 仓库里，所以单独上传。
"""

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

HF_SPACE = os.environ.get("HF_REPO", "donotthink/meme")


def main() -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[error] 缺少 HF_TOKEN")
        return 1

    app_py = Path(__file__).resolve().parent.parent / "hf_space" / "app.py"
    if not app_py.exists():
        print(f"[error] 找不到 {app_py}")
        return 1

    api = HfApi(token=token)
    print(f"[info] 上传 {app_py} → {HF_SPACE}/app.py")
    info = api.upload_file(
        path_or_fileobj=str(app_py),
        path_in_repo="app.py",
        repo_id=HF_SPACE,
        repo_type="space",
        commit_message="app.py: 启动时从 Dataset 拉取素材",
    )
    print(f"✅ 完成: {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
