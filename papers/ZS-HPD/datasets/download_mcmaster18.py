"""McMaster18 数据集获取脚本（论文表 1/2 的另一半列）。

来源：香港理工大学 Zhang Lei 主页的 CDM 数据集（Color Demosaicking）
      https://www4.comp.polyu.edu.hk/~cslzhang/CDM_Dataset.htm
      ｜直链 DATA/McM.zip，18 张 500×500，解压密码 McM_CDM（官方页面公开）
      ｜引用：Zhang, Wu, Buades, Li, "Color Demosaicking by Local Directional
        Interpolation and Nonlocal Adaptive Thresholding", JEI 2011

原包内是 8bit RGB TIFF（1.tif…18.tif），本脚本统一转为无损 PNG（McM01.png…McM18.png），
以便与 Kodak24 的读取路径完全一致（引擎只认 *.png）。

用法：
    python download_mcmaster18.py           # 下载并转换到 datasets/mcmaster18
    python download_mcmaster18.py --check    # 只校验已有文件
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE / "mcmaster18"
CACHE = HERE / "_download" / "McM.zip"

URL = "https://www4.comp.polyu.edu.hk/~cslzhang/DATA/McM.zip"
ZIP_PASSWORD = b"McM_CDM"  # 官方页面公开的解压密码，非私密凭据
EXPECTED = (500, 500)
COUNT = 18


def _probe(path: Path) -> tuple[int, int, str] | None:
    try:
        from PIL import Image

        with Image.open(path) as im:
            return im.size[0], im.size[1], im.mode
    except Exception:  # noqa: BLE001
        return None


def check() -> int:
    files = sorted(TARGET.glob("*.png"))
    ok, bad = 0, []
    for f in files:
        info = _probe(f)
        if info and info[:2] == EXPECTED and info[2] == "RGB":
            ok += 1
        else:
            bad.append((f.name, info))
    print(f"目录: {TARGET}")
    print(f"合格: {ok} / {COUNT}")
    for name, info in bad:
        print(f"  异常: {name} -> {info}")
    return 0 if ok == COUNT else 1


def download() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    existing = len(list(TARGET.glob("*.png")))
    if existing == COUNT:
        print(f"已存在 {COUNT} 张图，跳过下载")
        return check()

    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        print(f"下载 {URL}")
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as r:
            blob = r.read()
        CACHE.write_bytes(blob)
        print(f"已保存 {CACHE}（{len(blob) / 1024 / 1024:.1f} MB）")

    from PIL import Image

    with zipfile.ZipFile(CACHE) as z:
        for i in range(1, COUNT + 1):
            raw = z.read(f"McM/{i}.tif", pwd=ZIP_PASSWORD)
            im = Image.open(io.BytesIO(raw))
            if im.mode != "RGB":
                im = im.convert("RGB")
            im.save(TARGET / f"McM{i:02d}.png", optimize=True)
    print(f"已转换 {COUNT} 张到 {TARGET}")
    return check()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    sys.exit(check() if args.check else download())
