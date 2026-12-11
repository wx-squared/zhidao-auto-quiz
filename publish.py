"""一键把本项目推到 GitHub（需要已登录的 git 凭据）。

用法：
    python publish.py                # 仓库名默认 zhidao-auto-quiz
    python publish.py my-repo-name   # 自定义仓库名

做的事情：
  1. 检查仓库是否已存在（用 git ls-remote，不依赖 API token）
  2. 建 remote（已存在就更新 URL）
  3. push 当前分支到 origin

仓库需要你自己在 GitHub 网页先建一个空仓库（不勾 README），
因为推送用的是 git 凭据，而建仓库需要 GitHub App 的 administration 权限。
"""
from __future__ import annotations

import subprocess
import sys

OWNER = "wx-squared"
DEFAULT_REPO = "zhidao-auto-quiz"


def run(args, check=True):
    return subprocess.run(args, capture_output=True, text=True, check=False,
                          encoding="utf-8", errors="replace")


def main() -> int:
    repo = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_REPO
    url = f"https://github.com/{OWNER}/{repo}.git"

    print(f"目标仓库：{url}")

    probe = run(["git", "ls-remote", "--heads", url])
    if probe.returncode != 0:
        print("\n[!] 这个地址还访问不到，说明远程仓库还没建（或者没权限）。")
        print(f"    请先在浏览器打开 https://github.com/new 建一个空仓库，名字填：{repo}")
        print("    不要勾选 README / .gitignore / license，建完再跑一次本脚本。")
        print(f"\n    git 返回：{(probe.stderr or '').strip()[:200]}")
        return 2

    heads = [line.split("refs/heads/")[-1] for line in probe.stdout.splitlines() if "refs/heads/" in line]
    print(f"远程已有分支：{heads or '（空仓库）'}")

    has_origin = run(["git", "remote", "get-url", "origin"]).returncode == 0
    if has_origin:
        run(["git", "remote", "set-url", "origin", url])
    else:
        run(["git", "remote", "add", "origin", url])

    branch = run(["git", "rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip() or "main"
    print(f"推送分支：{branch}")

    push = subprocess.run(["git", "push", "-u", "origin", branch],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    print((push.stdout or "").strip())
    err = (push.stderr or "").strip()
    if err:
        print(err)

    if push.returncode != 0:
        print("\n[!] 推送失败。若是认证问题，执行一次：")
        print('    "C:/Program Files/Git/mingw64/bin/git-credential-manager.exe" github login')
        return 1

    print(f"\n✅ 完成：{url.replace('.git', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
