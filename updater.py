#!/usr/bin/env python3
"""
P2F (PoE2 Foundry) 零依赖内置自动更新模块（Python 3.9+ 标准库）
- 自动查询 GitHub Releases 最新版本
- 下载地址只来自 GitHub Releases API，且只允许 GitHub 官方域名
- 若 Release 附带 SHA256SUMS（或 <zip>.sha256），下载后强制校验哈希；
  只有存在哈希文件时才允许使用国内加速镜像兜底（镜像无法篡改内容）
- 覆盖前自动备份将被替换的文件，写入失败时自动回滚
- 严格保护用户个人文件（.env / runtime_settings.json / unique_tags.json / custom_logic.md）
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent
VERSION_FILE = ROOT / "VERSION"
BACKUP_DIR = ROOT / "backup"
# 更新源仓库：默认指向本 fork，避免上游 Release 覆盖本地的安全修复；可用环境变量覆盖
GITHUB_REPO = os.environ.get("P2F_UPDATE_REPO", "Sunkkw/poe2-foundry").strip()
LATEST_RELEASE_API = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"

# 只允许从这些 GitHub 官方域名发起下载（重定向到 objects.githubusercontent.com 由 urllib 自动跟随）
ALLOWED_DOWNLOAD_HOSTS = {"github.com", "api.github.com", "codeload.github.com"}
MIRROR_PREFIX = "https://ghfast.top/"
CHECKSUM_ASSET_NAMES = {"sha256sums", "sha256sums.txt", "checksums.txt"}

# 原地更新时默认保护的用户个人文件（若本地已存在则绝不覆盖）
USER_PRESERVE_FILES = {
    ".env",
    ".env.local",
    "output/runtime_settings.json",
    "output/uniques/unique_tags.json",
    "output/custom_logic.md",
}

# 绝不触碰的目录前缀
SKIP_PREFIXES = (".git/", "cache/", "__pycache__/", ".venv/", "venv/", "backup/")

HEADERS = {
    "User-Agent": "PoE2-Foundry-Updater/1.1",
    "Accept": "application/vnd.github+json",
}


def get_local_version() -> str:
    if VERSION_FILE.exists():
        v = VERSION_FILE.read_text(encoding="utf-8").strip()
        if v:
            return v.lstrip("vV")
    return "0.1.0"


def parse_version(v: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", (v or "").strip())]
    return tuple(nums) if nums else (0,)


def _is_allowed_github_url(url: str) -> bool:
    try:
        u = urllib.parse.urlparse(url)
    except Exception:
        return False
    return u.scheme == "https" and (u.hostname or "").lower() in ALLOWED_DOWNLOAD_HOSTS


def _fetch_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": HEADERS["User-Agent"]})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(1024 * 1024).decode("utf-8", errors="replace")


def _parse_checksum(text: str, asset_name: str) -> str:
    """支持 `sha256sum` 格式（<hex>  <filename>）或单行纯哈希。"""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines:
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", ln)
        if m and Path(m.group(2).strip()).name == asset_name:
            return m.group(1).lower()
    if len(lines) == 1 and re.fullmatch(r"[0-9a-fA-F]{64}", lines[0]):
        return lines[0].lower()
    return ""


def check_for_update(timeout: int = 12) -> dict:
    """检查 GitHub 最新 Release 版本。"""
    current = get_local_version()
    try:
        req = urllib.request.Request(LATEST_RELEASE_API, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        msg = "该仓库暂无 Release" if e.code == 404 else f"GitHub API HTTP {e.code}（可能触发限流，请稍后再试）"
        return {"ok": False, "current_version": current, "error": msg}
    except Exception as e:
        return {"ok": False, "current_version": current, "error": f"无法连接 GitHub（{e}）"}

    tag = (data.get("tag_name") or "").strip()
    latest = tag.lstrip("vV") or current
    has_update = parse_version(latest) > parse_version(current)

    # 优先选择挂载的 .zip 附件，其次回退 GitHub 自动生成的 zipball
    assets = data.get("assets") or []
    download_url = ""
    asset_name = ""
    asset_size = 0
    for asset in assets:
        aname = (asset.get("name") or "").strip()
        if aname.lower().endswith(".zip"):
            download_url = asset.get("browser_download_url") or ""
            asset_name = aname
            asset_size = int(asset.get("size") or 0)
            break

    checksum_url = ""
    if asset_name:
        for asset in assets:
            aname = (asset.get("name") or "").strip().lower()
            if aname in CHECKSUM_ASSET_NAMES or aname == f"{asset_name.lower()}.sha256":
                checksum_url = asset.get("browser_download_url") or ""
                break

    if not download_url:
        download_url = data.get("zipball_url") or ""
        asset_name = f"poe2-foundry-{tag or latest}.zip"

    return {
        "ok": True,
        "repo": GITHUB_REPO,
        "current_version": current,
        "latest_version": latest,
        "tag_name": tag or f"v{latest}",
        "has_update": has_update,
        "release_name": data.get("name") or tag or f"v{latest}",
        "release_notes": (data.get("body") or "").strip(),
        "release_url": data.get("html_url") or f"https://github.com/{GITHUB_REPO}/releases",
        "download_url": download_url,
        "checksum_url": checksum_url,
        "verified": bool(checksum_url),
        "asset_name": asset_name,
        "asset_size": asset_size,
        "published_at": data.get("published_at") or "",
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_fallback(
    url: str,
    dest: Path,
    expected_sha256: str = "",
    on_status: Callable[[str], None] | None = None,
) -> None:
    """
    优先直连 GitHub 下载。只有提供了 expected_sha256 时，才在直连失败后尝试加速镜像，
    且无论来源，下载完成后都必须通过哈希校验。
    """
    candidates = [("直连 GitHub", url)]
    if expected_sha256:
        candidates.append(("加速镜像", MIRROR_PREFIX + url))

    last_err: Exception | None = None
    for label, target in candidates:
        try:
            if on_status:
                on_status(f"正在通过 {label} 下载更新包…")
            req = urllib.request.Request(target, headers={"User-Agent": HEADERS["User-Agent"]})
            with urllib.request.urlopen(req, timeout=90) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                with dest.open("wb") as f:
                    while True:
                        chunk = resp.read(128 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if on_status and total > 0:
                            pct = min(99, int(downloaded * 100 / total))
                            on_status(f"正在下载更新包（{pct}% · {downloaded / 1048576:.1f}/{total / 1048576:.1f} MB）…")
            if not (dest.stat().st_size > 10_000 and zipfile.is_zipfile(dest)):
                last_err = RuntimeError("下载的文件不是有效的 zip 压缩包")
                continue
            if expected_sha256:
                actual = _sha256_file(dest)
                if actual != expected_sha256:
                    last_err = RuntimeError(f"SHA256 校验失败（{label}）：期望 {expected_sha256[:12]}…，实际 {actual[:12]}…")
                    continue
            return
        except Exception as e:
            last_err = e
    hint = "" if expected_sha256 else "（该 Release 未附带 SHA256SUMS，出于安全考虑不使用第三方镜像）"
    raise RuntimeError(f"更新包下载失败：{last_err}{hint}")


def _iter_release_files(src_root: Path):
    for src_file in src_root.rglob("*"):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(src_root).as_posix()
        if any(rel.startswith(pref) or f"/{pref}" in rel for pref in SKIP_PREFIXES):
            continue
        yield src_file, rel


def apply_update(
    preserve_user_files: bool = True,
    on_status: Callable[[str], None] | None = None,
) -> dict:
    """下载并安全原地覆盖更新当前项目文件（下载地址只来自 GitHub Releases API）。"""
    info = check_for_update()
    if not info.get("ok"):
        raise RuntimeError(info.get("error") or "检查更新失败")
    download_url = info.get("download_url") or ""
    if not download_url:
        raise RuntimeError("未找到可下载的更新压缩包")
    if not _is_allowed_github_url(download_url):
        raise RuntimeError(f"拒绝从非 GitHub 官方地址下载更新：{download_url}")

    expected_sha256 = ""
    checksum_url = info.get("checksum_url") or ""
    if checksum_url:
        if not _is_allowed_github_url(checksum_url):
            raise RuntimeError("哈希文件地址不是 GitHub 官方域名，已取消更新")
        if on_status:
            on_status("正在获取 SHA256 校验文件…")
        expected_sha256 = _parse_checksum(_fetch_text(checksum_url), info.get("asset_name") or "")
        if not expected_sha256:
            raise RuntimeError("Release 附带的校验文件中没有找到更新包的 SHA256，已取消更新")

    old_version = get_local_version()

    with tempfile.TemporaryDirectory(prefix="p2f_update_") as tmp_str:
        tmp_dir = Path(tmp_str)
        zip_path = tmp_dir / "release.zip"
        _download_with_fallback(download_url, zip_path, expected_sha256=expected_sha256, on_status=on_status)

        if on_status:
            on_status("正在校验压缩包结构…")
        extract_dir = tmp_dir / "extracted"
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = [n for n in zf.namelist() if n and not n.startswith("__MACOSX/")]
            if not any(n.endswith("web_ui.py") for n in names):
                raise RuntimeError("更新包校验失败：缺少核心文件 web_ui.py，已取消覆盖。")
            zf.extractall(extract_dir)

        # 剥离顶层单一文件夹（如 PoE2-Foundry-v0.2.0/）
        top_entries = [p for p in extract_dir.iterdir() if p.name != "__MACOSX"]
        src_root = top_entries[0] if (len(top_entries) == 1 and top_entries[0].is_dir()) else extract_dir
        if not (src_root / "web_ui.py").exists():
            raise RuntimeError("解压目录结构异常，未找到 web_ui.py，已取消更新。")

        # 先计算写入计划，再备份，最后写入；任何一步失败都回滚
        plan: list[tuple[Path, Path, str]] = []
        preserved: list[str] = []
        for src_file, rel in _iter_release_files(src_root):
            dest_file = (ROOT / rel).resolve()
            if ROOT not in dest_file.parents:
                raise RuntimeError(f"更新包包含越界路径：{rel}，已取消更新")
            if preserve_user_files and rel in USER_PRESERVE_FILES and dest_file.exists():
                preserved.append(rel)
                # 如果是 custom_logic.md，把官方最新版另存一份供参考
                if rel == "output/custom_logic.md":
                    ref_path = ROOT / "output" / "custom_logic.latest.md"
                    ref_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_file, ref_path)
                continue
            plan.append((src_file, dest_file, rel))

        backup_root = BACKUP_DIR / f"v{old_version}-{time.strftime('%Y%m%d-%H%M%S')}"
        if on_status:
            on_status(f"正在备份将被替换的文件到 {backup_root.relative_to(ROOT).as_posix()}/ …")
        backed_up: list[tuple[Path, Path]] = []
        created: list[Path] = []
        for _src, dest_file, rel in plan:
            if dest_file.exists():
                bak = backup_root / rel
                bak.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest_file, bak)
                backed_up.append((bak, dest_file))

        if on_status:
            on_status("正在安全写入新版本文件（保护你的本地配置）…")
        updated_count = 0
        try:
            for src_file, dest_file, _rel in plan:
                existed = dest_file.exists()
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dest_file)
                if not existed:
                    created.append(dest_file)
                updated_count += 1
        except Exception as e:
            if on_status:
                on_status("写入失败，正在回滚到更新前的版本…")
            for bak, dest_file in backed_up:
                try:
                    shutil.copy2(bak, dest_file)
                except Exception:
                    pass
            for f in created:
                try:
                    f.unlink()
                except Exception:
                    pass
            raise RuntimeError(f"写入新版本失败，已回滚：{e}") from e

        # 恢复 macOS 启动脚本可执行权限
        start_cmd = ROOT / "start.command"
        if start_cmd.exists() and os.name != "nt":
            try:
                start_cmd.chmod(start_cmd.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            except Exception:
                pass

        new_ver = get_local_version()
        if on_status:
            on_status(f"更新完成（v{new_ver}，共更新 {updated_count} 个文件），正在重启服务…")

        return {
            "ok": True,
            "old_version": old_version,
            "new_version": new_ver,
            "updated_files": updated_count,
            "preserved_files": preserved,
            "backup_dir": backup_root.relative_to(ROOT).as_posix() if backed_up else "",
            "sha256_verified": bool(expected_sha256),
        }
