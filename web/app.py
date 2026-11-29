"""复现工作台后端（FastAPI）。

只做三件事：读写实验元数据、把实验目录里的真实产物（指标/图像/日志/断点）暴露给前端、
把控制命令写进 control.json。实验本身永远跑在独立进程里，所以关掉工作台不影响实验。
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLATFORM_DIR = ROOT / "platform"
for _p in (str(ROOT), str(PLATFORM_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from experiment_manager import db as dbm
from experiment_manager import report as rpt
from experiment_manager import service
from resource_monitor.sampler import query_cpu, query_gpus

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(title="深度学习论文复现工作台", version="0.1.0")
_conn = dbm.ResilientConnection(dbm.DB_PATH)


# ------------------------------------------------------------------ 通用

def _exp(exp_id: str) -> dict:
    exp = service.sync(_conn, exp_id)
    if not exp:
        raise HTTPException(404, f"实验不存在：{exp_id}")
    return exp


def _paper_of(exp: dict) -> dict:
    return service.get_paper(exp["paper_id"])


def _paper_results(exp: dict) -> dict:
    paper = _paper_of(exp)
    return rpt.load_paper_results(Path(paper["_dir"]) / paper["paper_results"])


def _env_info() -> dict:
    import platform as pf

    info = {
        "平台": f"{pf.system()} {pf.release()}",
        "Python": pf.python_version(),
        "CPU": pf.processor() or "—",
    }
    gpu = query_gpus()
    info["GPU"] = ", ".join(f"{g['name']} ({g['mem_total_mb'] / 1024:.0f}GB)" for g in gpu["gpus"]) or "未检测到"
    try:
        import torch

        info["PyTorch"] = torch.__version__
        info["CUDA (torch)"] = torch.version.cuda or "cpu-only"
        info["cuDNN"] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "—"
    except Exception:  # noqa: BLE001
        info["PyTorch"] = "未安装"
    return info


# ------------------------------------------------------------------ 基础接口

@app.get("/api/health")
def health():
    return {"ok": True, "time": time.strftime("%Y-%m-%d %H:%M:%S")}


@app.get("/api/system")
def system():
    gpu = query_gpus()
    return {"gpu": gpu, "cpu": query_cpu(), "env": _env_info()}


@app.get("/api/papers")
def api_papers():
    out = []
    for p in service.list_papers():
        base = Path(p["_dir"])
        results = rpt.load_paper_results(base / p["paper_results"])
        exps = dbm.list_experiments(_conn, paper_id=p["id"], limit=200)
        done = [e for e in exps if e["status"] == "completed" and e["mode"] == "standard"]
        out.append(
            {
                "id": p["id"],
                "title_en": p["title_en"],
                "title_zh": p["title_zh"],
                "venue": p["venue"],
                "authors": p["authors"],
                "links": p["links"],
                "status": p.get("status", {}),
                "experiment_counts": {
                    "total": len(exps),
                    "completed": len([e for e in exps if e["status"] == "completed"]),
                    "standard_completed": len(done),
                    "running": len([e for e in exps if e["status"] in service.ACTIVE_STATUSES]),
                },
                "paper_results_available": len(results.get("results", [])),
            }
        )
    return out


@app.get("/api/papers/{paper_id}")
def api_paper(paper_id: str):
    p = service.get_paper(paper_id)
    base = Path(p["_dir"])
    docs = []
    for key, rel in (p.get("documents") or {}).items():
        f = base / rel
        docs.append(
            {
                "key": key,
                "path": rel,
                "exists": f.exists(),
                "size": f.stat().st_size if f.exists() else 0,
            }
        )
    upstream = base / "upstream"
    files = sorted(x.name for x in upstream.iterdir() if x.is_file()) if upstream.exists() else []
    return {
        **{k: v for k, v in p.items() if not k.startswith("_")},
        "dir": p["_dir"],
        "documents_detail": docs,
        "upstream_files": files,
        "dataset_images": len(list((base / p["dataset_dir"]).glob("*.png"))),
        "experiments": dbm.list_experiments(_conn, paper_id=p["id"], limit=50),
    }


@app.get("/api/papers/{paper_id}/files/{rel_path:path}")
def api_paper_file(paper_id: str, rel_path: str):
    p = service.get_paper(paper_id)
    base = Path(p["_dir"]).resolve()
    target = (base / rel_path).resolve()
    if not str(target).startswith(str(base)) or not target.exists():
        raise HTTPException(404, "文件不存在")
    return FileResponse(target)


# ------------------------------------------------------------------ 实验

class CreateReq(BaseModel):
    paper_id: str
    mode: str = "quick"
    name: str | None = None
    purpose: str = ""
    seed: int | None = None
    overrides: dict = Field(default_factory=dict)


@app.get("/api/experiments")
def api_experiments(paper_id: str | None = None, limit: int = 100):
    service.sync_all(_conn, paper_id=paper_id)
    return dbm.list_experiments(_conn, paper_id=paper_id, limit=limit)


@app.post("/api/experiments")
def api_create(req: CreateReq):
    try:
        exp = service.create_experiment(
            _conn,
            req.paper_id,
            mode=req.mode,
            name=req.name,
            purpose=req.purpose,
            overrides=req.overrides,
            seed=req.seed,
        )
    except KeyError as exc:
        raise HTTPException(400, str(exc)) from exc
    return exp


@app.get("/api/experiments/{exp_id}")
def api_experiment(exp_id: str):
    exp = _exp(exp_id)
    exp["paper"] = {k: v for k, v in _paper_of(exp).items() if not k.startswith("_")}
    exp["state_file"] = json.loads((Path(exp["dir"]) / "state.json").read_text(encoding="utf-8")) if (Path(exp["dir"]) / "state.json").exists() else {}
    ckpt_dir = Path(exp["dir"]) / "checkpoints"
    manifest = {}
    if (ckpt_dir / "manifest.json").exists():
        manifest = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
    exp["checkpoints"] = {
        "count": len(manifest.get("entries", {})),
        "latest": manifest.get("latest"),
        "entries": sorted(manifest.get("entries", {}).values(), key=lambda e: (e["image_index"], e["step"]))[-5:],
        "bytes": sum(e.get("bytes", 0) for e in manifest.get("entries", {}).values()),
    }
    exp["innovations"] = _innovations(exp)
    exp["disk"] = service.disk_usage(exp)
    return exp


def _innovations(exp: dict) -> list[dict]:
    sys.path.insert(0, str(Path(exp["dir"]).parents[0]))
    paper = _paper_of(exp)
    repro = Path(paper["_dir"]) / "reproduction"
    if str(repro) not in sys.path:
        sys.path.insert(0, str(repro))
    try:
        from innovations import describe

        return describe(exp.get("config") or {})
    except Exception:  # noqa: BLE001
        return []


@app.post("/api/experiments/{exp_id}/{action}")
def api_action(exp_id: str, action: str):
    _exp(exp_id)
    handlers = {
        "start": service.start,
        "pause": service.pause,
        "resume": service.resume,
        "stop": service.stop,
        "retry": service.retry,
        "rerun": service.rerun,
    }
    if action not in handlers:
        raise HTTPException(400, f"未知操作：{action}")
    try:
        if action == "rerun":
            return handlers[action](_conn, exp_id)
        return handlers[action](_conn, exp_id)
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/experiments/{exp_id}/metrics")
def api_metrics(exp_id: str, tail: int = 2000):
    exp = _exp(exp_id)
    return service.read_metrics(exp, tail=tail)


@app.get("/api/experiments/{exp_id}/images")
def api_images(exp_id: str):
    exp = _exp(exp_id)
    rows = service.read_images(exp)
    out_dir = Path(exp["dir"]) / "outputs"
    for r in rows:
        stem = Path(r["name"]).stem
        r["assets"] = {
            k: f"/api/experiments/{exp_id}/assets/{k}/{stem}.png"
            for k in ("clean", "noisy", "denoised")
            if (out_dir / k / f"{stem}.png").exists()
        }
    return rows


@app.get("/api/experiments/{exp_id}/events")
def api_events(exp_id: str, tail: int = 200):
    return service.read_events(_exp(exp_id), tail=tail)


@app.get("/api/experiments/{exp_id}/resources")
def api_resources(exp_id: str, tail: int = 3600):
    return service.read_resources(_exp(exp_id), tail=tail)


@app.get("/api/experiments/{exp_id}/log", response_class=PlainTextResponse)
def api_log(exp_id: str, tail: int = 200):
    return service.read_log(_exp(exp_id), tail_lines=tail)


@app.get("/api/experiments/{exp_id}/assets/{kind}/{name}")
def api_asset(exp_id: str, kind: str, name: str):
    exp = _exp(exp_id)
    if kind not in ("clean", "noisy", "denoised", "derived"):
        raise HTTPException(400, "未知资源类型")
    base = (Path(exp["dir"]) / "outputs" / kind).resolve()
    target = (base / name).resolve()
    if not str(target).startswith(str(base)) or not target.exists():
        raise HTTPException(404, "资源不存在")
    return FileResponse(target, media_type="image/png")


@app.get("/api/experiments/{exp_id}/derived/{kind}/{name}")
def api_derived(exp_id: str, kind: str, name: str, box: str | None = None, scale: int = 3):
    """按需生成残差图 / 误差热力图 / 局部放大（真实计算，结果缓存到 outputs/derived）。"""
    from visualization import images as viz

    exp = _exp(exp_id)
    out_dir = Path(exp["dir"]) / "outputs"
    stem = Path(name).stem
    clean = out_dir / "clean" / f"{stem}.png"
    noisy = out_dir / "noisy" / f"{stem}.png"
    denoised = out_dir / "denoised" / f"{stem}.png"
    if not (noisy.exists() and denoised.exists()):
        raise HTTPException(404, "缺少原图或结果图")

    suffix = f"_{box}_{scale}" if kind == "zoom" and box else ""
    target = out_dir / "derived" / f"{stem}_{kind}{suffix}.png"
    if not target.exists():
        try:
            if kind == "residual":
                viz.residual_image(noisy, denoised, target)
            elif kind == "heatmap":
                if not clean.exists():
                    raise HTTPException(400, "没有干净参考图（真实噪声场景），无法生成误差热力图")
                viz.error_heatmap(clean, denoised, target)
            elif kind == "zoom":
                if not clean.exists():
                    raise HTTPException(400, "缺少干净参考图，无法做三图局部对比")
                b = tuple(int(v) for v in (box or "96,96,160,160").split(","))
                viz.zoom(clean, noisy, denoised, target, b, scale=scale)
            elif kind == "strip":
                viz.side_by_side([p for p in (clean, noisy, denoised) if p.exists()], target)
            else:
                raise HTTPException(400, "未知派生图类型")
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, f"生成失败：{exc}") from exc
    return FileResponse(target, media_type="image/png")


@app.get("/api/experiments/{exp_id}/compare")
def api_compare(exp_id: str):
    exp = _exp(exp_id)
    return rpt.compare(exp, _paper_results(exp))


@app.get("/api/papers/{paper_id}/chart")
def api_paper_chart(paper_id: str, kind: str = "loss", fmt: str = "png"):
    """论文级图表：第三轮损失敏感性总览，数据源为真实实验聚合 JSON。"""
    from visualization import charts

    p = service.get_paper(paper_id)
    base = Path(p["_dir"])
    if fmt not in ("png", "svg", "pdf"):
        raise HTTPException(400, "只支持 png/svg/pdf")
    if kind != "loss":
        raise HTTPException(400, "未知图表类型")
    src = base / "reports" / "loss_sensitivity_analysis.json"
    if not src.exists():
        raise HTTPException(404, "缺少 loss_sensitivity_analysis.json，请先运行分析脚本")
    analysis = json.loads(src.read_text(encoding="utf-8"))
    out = base / "reports" / "charts" / f"loss_sensitivity.{fmt}"
    try:
        charts.plot_loss_sensitivity(analysis, out, fmt)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    media = {"png": "image/png", "svg": "image/svg+xml", "pdf": "application/pdf"}[fmt]
    return FileResponse(out, media_type=media, filename=f"{paper_id}_loss_sensitivity.{fmt}")


@app.get("/api/experiments/{exp_id}/chart")
def api_chart(exp_id: str, kind: str = "metrics", fmt: str = "png"):
    from visualization import charts

    exp = _exp(exp_id)
    if fmt not in ("png", "svg", "pdf"):
        raise HTTPException(400, "只支持 png/svg/pdf")
    out = Path(exp["dir"]) / "results" / "charts" / f"{kind}.{fmt}"
    try:
        if kind == "metrics":
            charts.plot_metrics(service.read_metrics(exp), out, fmt)
        elif kind == "per_image":
            charts.plot_per_image(service.read_images(exp), out, fmt)
        elif kind == "resources":
            charts.plot_resources(service.read_resources(exp), out, fmt)
        elif kind == "caes":
            charts.plot_caes(
                service.read_metrics(exp),
                service.read_images(exp),
                out,
                fmt,
                thresholds=(exp.get("config") or {}).get("caes"),
            )
        else:
            raise HTTPException(400, "未知图表类型")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    media = {"png": "image/png", "svg": "image/svg+xml", "pdf": "application/pdf"}[fmt]
    return FileResponse(out, media_type=media, filename=f"{exp_id}_{kind}.{fmt}")


@app.get("/api/experiments/{exp_id}/report")
def api_report(exp_id: str, fmt: str = "md"):
    exp = _exp(exp_id)
    images = service.read_images(exp)
    comparison = rpt.compare(exp, _paper_results(exp))
    out_dir = Path(exp["dir"]) / "results" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    if fmt == "json":
        payload = {
            "experiment": {k: v for k, v in exp.items() if k not in ("config_json",)},
            "config": exp.get("config"),
            "images": images,
            "comparison": comparison,
            "env": _env_info(),
        }
        target = out_dir / f"{exp_id}.json"
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return FileResponse(target, media_type="application/json", filename=target.name)

    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["index", "name", "psnr_noisy", "psnr_final", "ssim_final", "time_s", "peak_mem_mb", "params", "steps"])
        for r in images:
            writer.writerow([r["index"], r["name"], r["psnr_noisy"], r["psnr_final"], r["ssim_final"], r["time_s"], r.get("peak_mem_mb"), r.get("params"), r.get("steps")])
        target = out_dir / f"{exp_id}.csv"
        target.write_text(buf.getvalue(), encoding="utf-8-sig")
        return FileResponse(target, media_type="text/csv", filename=target.name)

    notes = {
        "实现差异": "官方代码与论文描述存在若干差异，详见 documents/implementation_differences.md，影响与判定见第 5 节。",
        "结论边界": "复现结论仅覆盖本次运行的图片数量与随机种子，未做多 seed 统计。",
    }
    md = rpt.build_report_markdown(exp, images, comparison, _env_info(), notes)
    target = out_dir / f"{exp_id}.md"
    target.write_text(md, encoding="utf-8")
    return FileResponse(target, media_type="text/markdown", filename=target.name)


@app.get("/api/overview")
def api_overview():
    """论文级复现进度总览：每个条件挑一条最合适的实验来对照。

    挑选顺序：条件可比（全量 / 标准模式 / 同噪声）优先，其次创建时间最新。
    这样后来的快速验证实验不会把已经完成的正式复现挤掉。
    """
    rows = []
    for p in service.list_papers():
        results = rpt.load_paper_results(Path(p["_dir"]) / p["paper_results"])
        raw = dbm.list_experiments(_conn, paper_id=p["id"], limit=100)
        # 未完成的先同步一次，避免 DB 状态滞后导致总览显示「待复现」
        exps = [service.sync(_conn, e["id"]) if e["status"] != "completed" else e for e in raw]
        exps = [e for e in exps if e["status"] == "completed"]
        for entry in results.get("results", []):
            matched = [
                e
                for e in exps
                if e["config"]
                and e["config"].get("noise", {}).get("type") == entry["noise"]
                and int(e["config"].get("noise", {}).get("level", -1)) == int(entry["level"])
            ]
            scored = []
            for e in matched:
                cmp_rows = rpt.compare(e, results)["rows"]
                row = next((r for r in cmp_rows if r["key"] == entry["key"]), None)
                scored.append((bool(row and row.get("comparable")), e.get("created_at") or "", e, row))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            best, best_row = (scored[0][2], scored[0][3]) if scored else (None, None)
            rows.append(
                {
                    "paper_id": p["id"],
                    "condition": f"{entry['dataset']} · {entry['noise']} · {entry['level']}",
                    "paper_psnr": entry["paper_psnr"],
                    "paper_ssim": entry["paper_ssim"],
                    "experiment_id": best["id"] if best else None,
                    "repro_psnr": (best.get("summary") or {}).get("avg_psnr_final") if best else None,
                    "repro_ssim": (best.get("summary") or {}).get("avg_ssim_final") if best else None,
                    "count": (best.get("summary") or {}).get("count") if best else None,
                    "comparable": bool(best_row and best_row.get("comparable")),
                    "delta_psnr": (best_row or {}).get("delta_psnr"),
                    "mode": best.get("mode") if best else None,
                    "verdict": "已有复现" if best else "未复现",
                }
            )
    return {"rows": rows, "env": _env_info()}


# ------------------------------------------------------------------ 静态页面

@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ------------------------------------------------------------------ 后台状态同步

_sync_stop = threading.Event()


def _sync_loop() -> None:
    while not _sync_stop.is_set():
        try:
            service.sync_all(_conn)
        except Exception:  # noqa: BLE001
            pass
        _sync_stop.wait(2.0)


@app.on_event("startup")
def _startup() -> None:
    t = threading.Thread(target=_sync_loop, daemon=True)
    t.start()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)
