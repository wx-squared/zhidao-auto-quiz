"""一键发布到 GitHub：读取本机已存的 GitHub 凭据 → 建仓库（如缺）→ 推送。

用法：
    python publish.py                     # 默认仓库名 zhidao-auto-quiz
    python publish.py my-repo-name        # 自定义仓库名
    python publish.py --private           # 建成私有仓库
    python publish.py --dry-run           # 只看要做啥，不真推

凭据来源（按顺序尝试）：
  1. 环境变量 GITHUB_TOKEN / GH_TOKEN
  2. Windows 凭据管理器里的 "GitHub - https://api.github.com/<user>"（GitHub Desktop / GCM 存的）

任何一步失败都会打印可执行的下一步，不会静默挂掉。
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from ctypes import wintypes

API = "https://api.github.com"
DEFAULT_REPO = "zhidao-auto-quiz"


# --------------------------------------------------------------------------- #
# 凭据
# --------------------------------------------------------------------------- #
class _CREDENTIAL(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_byte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


def _credman_secret(target: str) -> str | None:
    """从 Windows 凭据管理器读一个 Generic 凭据（本机自己的凭据）。"""
    if sys.platform != "win32":
        return None
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                 ctypes.POINTER(ctypes.c_void_p)]
    advapi.CredReadW.restype = wintypes.BOOL
    advapi.CredFree.argtypes = [ctypes.c_void_p]

    ptr = ctypes.c_void_p()
    if not advapi.CredReadW(target, 1, 0, ctypes.byref(ptr)):  # 1 = CRED_TYPE_GENERIC
        return None
    try:
        cred = ctypes.cast(ptr, ctypes.POINTER(_CREDENTIAL)).contents
        if not cred.CredentialBlobSize:
            return ""
        raw = ctypes.string_at(cred.CredentialBlob, cred.CredentialBlobSize)
        utf16 = raw.decode("utf-16-le", errors="ignore").rstrip("\x00")
        if utf16 and all(32 <= ord(c) < 127 for c in utf16):
            return utf16
        return raw.decode("utf-8", errors="ignore").rstrip("\x00")
    finally:
        advapi.CredFree(ptr)


def load_token() -> tuple[str, str] | tuple[None, None]:
    """返回 (token, login)；login 可能为空，后面用 API 补。"""
    for env in ("GITHUB_TOKEN", "GH_TOKEN"):
        tok = os.environ.get(env, "").strip()
        if tok:
            return tok, ""
    for target in (
        "GitHub - https://api.github.com/wx-squared",
        "git:https://github.com",
    ):
        tok = _credman_secret(target)
        if tok and tok.startswith(("ghp_", "gho_", "ghu_", "ghs_", "github_pat_")):
            return tok, ""
    return None, None


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
def api(method: str, path: str, token: str, body: dict | None = None):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("User-Agent", "zhidao-auto-quiz-publisher")
    if data:
        req.add_header("Content-Type", "application/json; charset=utf-8")
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        payload = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(payload)
        except Exception:
            return exc.code, {"message": payload[:300]}
    except Exception as exc:  # 网络层
        return 0, {"message": str(exc)}


def git(*args: str) -> tuple[int, str]:
    proc = subprocess.run(["git", *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    return proc.returncode, ((proc.stdout or "") + (proc.stderr or "")).strip()


# --------------------------------------------------------------------------- #
def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    repo = args[0] if args else DEFAULT_REPO
    private = "--private" in flags
    dry = "--dry-run" in flags

    desc = ("知到（智慧树）PC 端全自动看课 + 弹题应答 · 纯视觉 RPA，"
            "OCR 识别弹题，试错作答，不抓包不改协议")

    token, _ = load_token()
    if not token:
        print("[x] 没找到 GitHub 凭据。两种办法任选：")
        print("    1) 设环境变量：set GITHUB_TOKEN=ghp_xxx")
        print("    2) 登录一次 GitHub Desktop / Git Credential Manager")
        return 2

    status, me = api("GET", "/user", token)
    if status != 200:
        print(f"[x] 凭据无效（HTTP {status}）：{me.get('message')}")
        print("    重新登录：\"C:/Program Files/Git/mingw64/bin/git-credential-manager.exe\" github login")
        return 2
    owner = me["login"]
    print(f"账号：{owner}")

    # ---- 仓库 ----
    status, info = api("GET", f"/repos/{owner}/{repo}", token)
    if status == 200:
        print(f"仓库已存在：{info['html_url']}  (private={info['private']})")
    elif status == 404:
        if dry:
            print(f"[dry-run] 会创建仓库 {owner}/{repo} private={private}")
        else:
            status, info = api("POST", "/user/repos", token, {
                "name": repo, "description": desc,
                "private": private, "auto_init": False,
            })
            if status not in (200, 201):
                print(f"[x] 创建仓库失败（HTTP {status}）：{info.get('message')}")
                return 3
            print(f"仓库已创建：{info['html_url']}  (private={info['private']})")
    else:
        print(f"[x] 查询仓库失败（HTTP {status}）：{info.get('message')}")
        return 3

    # ---- 推送 ----
    code, branch = git("rev-parse", "--abbrev-ref", "HEAD")
    branch = branch or "main"
    clean = f"https://github.com/{owner}/{repo}.git"
    auth = f"https://x-access-token:{token}@github.com/{owner}/{repo}.git"

    code, cur = git("remote", "get-url", "origin")
    if code != 0 or not cur:
        git("remote", "add", "origin", clean)
    else:
        git("remote", "set-url", "origin", clean)

    if dry:
        print(f"[dry-run] 会推送分支 {branch} → {clean}")
        return 0

    print(f"推送 {branch} → {clean} …")
    code, out = git("-c", "credential.helper=", "push", auth, branch)
    # 输出里可能带 token，逐行脱敏
    for line in out.splitlines():
        print("   ", line.replace(token, "<token>"))
    if code != 0:
        print("[x] 推送失败，通常是凭据没有 repo 写权限")
        return 4

    git("remote", "set-url", "origin", clean)     # 别把 token 留在 .git/config
    git("update-ref", f"refs/remotes/origin/{branch}", "HEAD")
    git("branch", f"--set-upstream-to=origin/{branch}", branch)
    print(f"\n✅ 完成：https://github.com/{owner}/{repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
