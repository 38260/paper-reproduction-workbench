"""Kodak24 数据集获取脚本。

官方地址（r0k.us）在本机网络环境下返回 403（Cloudflare 拦截），因此提供镜像回退：
优先尝试官方地址，失败则用 GitHub 上的无损原始副本（与官方 24 张 PNG 一致，768×512）。

用法：
    python download_kodak24.py            # 下载到 datasets/kodak24
    python download_kodak24.py --check     # 只校验已有文件
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE / "kodak24"

OFFICIAL = "https://r0k.us/graphics/kodak/kodak/kodim{n:02d}.png"
MIRROR = "https://codeload.github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/tar.gz/refs/heads/master"

# 官方 24 张图的尺寸（768×512），用于校验下载完整性
EXPECTED = (768, 512)


def _probe_size(path: Path) -> tuple[int, int] | None:
    try:
        from PIL import Image

        with Image.open(path) as im:
            return im.size
    except Exception:  # noqa: BLE001
        return None


def check() -> int:
    files = sorted(TARGET.glob("*.png"))
    ok, bad = 0, []
    for f in files:
        size = _probe_size(f)
        if size == EXPECTED:
            ok += 1
        else:
            bad.append((f.name, size))
    print(f"目录: {TARGET}")
    print(f"合格: {ok} / 24")
    for name, size in bad:
        print(f"  异常: {name} 尺寸={size}")
    return 0 if ok == 24 else 1


def download() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    missing = [i for i in range(1, 25) if not (TARGET / f"kodim{i:02d}.png").exists()]
    if not missing:
        print("已存在 24 张图，跳过下载")
        return check()

    ok_official = 0
    for i in missing:
        url = OFFICIAL.format(n=i)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = r.read()
            (TARGET / f"kodim{i:02d}.png").write_bytes(data)
            ok_official += 1
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"官方源失败 {url}: {exc}")
            break

    if ok_official == 0:
        print("官方源不可用，改用 GitHub 镜像（MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite）")
        import io
        import tarfile

        req = urllib.request.Request(MIRROR, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as r:
            blob = r.read()
        print(f"镜像大小 {len(blob) / 1024 / 1024:.1f} MB, sha256={hashlib.sha256(blob).hexdigest()[:16]}")
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            for member in tar.getmembers():
                name = Path(member.name).name
                if not name.lower().endswith(".png"):
                    continue
                try:
                    idx = int("".join(ch for ch in name if ch.isdigit()))
                except ValueError:
                    continue
                if 1 <= idx <= 24:
                    f = tar.extractfile(member)
                    if f is None:
                        continue
                    (TARGET / f"kodim{idx:02d}.png").write_bytes(f.read())
    return check()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    sys.exit(check() if args.check else download())
