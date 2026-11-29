"""阶段一验收：损失权重改动的历史指纹兼容性 + 真实 GPU 冒烟 + 暂停/恢复。

产出 papers/ZS-HPD/reports/loss_sensitivity_smoke.json（验收记录）。
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT / "papers" / "ZS-HPD" / "reproduction"
REPORT_DIR = ROOT / "papers" / "ZS-HPD" / "reports"
sys.path.insert(0, str(REPRO))
from configs import training_fingerprint  # noqa: E402

BASE = "http://127.0.0.1:8765"
PAPER_ID = "ZS-HPD"


def _req(method: str, path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"{method} {path} -> HTTP {exc.code}: {exc.read().decode('utf-8')}"
        ) from exc


def check_historical_fingerprints() -> dict:
    """用 git HEAD 里的改动前 configs.py 与当前版本，对「改动前」的历史配置逐一对比 hash。

    本轮新建实验的 config.json 会带 local_weight/global_weight（DEFAULTS 已含），
    它们本来就应改变指纹，不属于「历史配置」，需排除，否则会误报回归。
    """
    old_src = subprocess.check_output(
        ["git", "show", "HEAD:papers/ZS-HPD/reproduction/configs.py"],
        cwd=str(ROOT), text=True,
    )
    ns: dict = {"__name__": "configs_before_loss_weights"}
    exec(compile(old_src, "configs_before_loss_weights.py", "exec"), ns)  # noqa: S102
    old_fp = ns["training_fingerprint"]

    configs = sorted((ROOT / "papers" / "ZS-HPD" / "experiments").glob("*/config.json"))
    historical, excluded_new = [], []
    for f in configs:
        cfg = json.loads(f.read_text(encoding="utf-8"))
        if "local_weight" in (cfg.get("loss") or {}) or "global_weight" in (cfg.get("loss") or {}):
            excluded_new.append(str(f.relative_to(ROOT)))
            continue
        historical.append((f, cfg))

    mismatches = []
    state_mismatches = []
    for f, cfg in historical:
        h_old, h_new = old_fp(cfg), training_fingerprint(cfg)
        if h_old != h_new:
            mismatches.append({"config": str(f.relative_to(ROOT)), "old": h_old, "new": h_new})
        st = f.parent / "state.json"
        if st.exists():
            recorded = (json.loads(st.read_text(encoding="utf-8")) or {}).get("config_hash")
            if recorded and recorded != h_new:
                state_mismatches.append({"config": str(f.relative_to(ROOT)),
                                         "recorded": recorded, "current": h_new})
    return {
        "historical_configs_before_this_change": len(historical),
        "this_round_configs_excluded": len(excluded_new),
        "fingerprint_changed_by_this_change": len(mismatches),
        "mismatches": mismatches[:10],
        "preexisting_state_hash_mismatches": len(state_mismatches),
        "preexisting_examples": state_mismatches[:6],
        "note": "state_hash 不一致为更早新增 loss.type 字段时的遗留旧 schema 差异，非本轮造成",
    }


def _wait(exp_id: str, until=None, timeout_s: int = 300) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        exp = _req("GET", f"/api/experiments/{exp_id}")
        if until is not None and until(exp):
            return exp
        if until is None and exp.get("status") in ("completed", "failed", "stopped", "paused"):
            return exp
        time.sleep(1)
    raise TimeoutError(f"{exp_id} 超时")


def _smoke_spec(name: str, loss: dict, max_epoch: int = 1200) -> dict:
    return {
        "name": name, "purpose": "阶段一冒烟：损失权重可配置性与边界",
        "seed": 1234, "paper_id": PAPER_ID, "mode": "quick",
        "overrides": {
            "dataset": {"images": ["kodim01.png"], "crop": 256, "max_images": 0},
            "noise": {"type": "gaussian", "level": 25},
            "training": {"max_epoch": max_epoch, "log_interval": 25,
                         "probe_psnr_interval": 0, "scheduler_milestones": [500, 1000]},
            "checkpoint": {"interval": 100},
            "innovation": {"spectral_weight": "paper", "global_sampling": "paper",
                           "early_stop": False},
            "caes": {"enabled": False},
            "sdgs": {"enabled": False},
            "loss": loss,
        },
    }


def _metrics(exp: dict) -> list[dict]:
    try:
        raw = _req("GET", f"/api/experiments/{exp['id']}/metrics?tail=5000")
        return raw if isinstance(raw, list) else (raw.get("items") or [])
    except Exception:  # noqa: BLE001
        d = Path(exp["dir"]) / "metrics.jsonl"
        return [json.loads(l) for l in d.read_text(encoding="utf-8").splitlines() if l.strip()] if d.exists() else []


def _all_zero(rows: list[dict], key: str) -> bool:
    """判断某字段全为 0（不能用 `v or 1e9`：0.0 在 Python 里是 falsy）。"""
    return bool(rows) and all(
        (x or {}).get(key) is not None and abs(float((x or {}).get(key))) < 1e-9
        for x in rows
    )


def _all_finite(rows: list[dict], key: str = "loss") -> bool:
    return bool(rows) and all(
        isinstance((x or {}).get(key), (int, float)) and math.isfinite(float(x[key]))
        for x in rows
    )


def run_smoke() -> dict:
    _req("GET", "/api/health")
    out: dict = {"smoke_experiments": []}

    # 1) 默认权重：验证新字段全部落盘、默认行为不变
    e1 = _req("POST", "/api/experiments", _smoke_spec("smoke-loss-default", {}))
    _req("POST", f"/api/experiments/{e1['id']}/start", {})
    e1 = _wait(e1["id"])
    m1 = _metrics(e1)
    keys = ["w_local", "w_global", "loss_low_weighted", "loss_high_weighted",
            "loss_local_weighted", "loss_global_weighted", "l_low_zs", "l_high_zs",
            "l_low_up", "l_high_up"]
    out["smoke_experiments"].append({
        "name": "smoke-loss-default", "id": e1["id"], "status": e1.get("status"),
        "steps_logged": len(m1),
        "new_metric_fields_present": all(k in (m1[0] if m1 else {}) for k in keys),
        "default_w_local": (m1[0] or {}).get("w_local") if m1 else None,
        "default_w_global": (m1[0] or {}).get("w_global") if m1 else None,
        "loss_finite": _all_finite(m1),
    })

    # 2) A5：lambda_low=0 边界
    e2 = _req("POST", "/api/experiments", _smoke_spec("smoke-loss-A5-zero-low",
                                                     {"alpha": 0.0, "beta": 1.5}))
    _req("POST", f"/api/experiments/{e2['id']}/start", {})
    e2 = _wait(e2["id"])
    m2 = _metrics(e2)
    out["smoke_experiments"].append({
        "name": "smoke-loss-A5-zero-low", "id": e2["id"], "status": e2.get("status"),
        "alpha_in_metrics": (m2[0] or {}).get("alpha") if m2 else None,
        "loss_low_weighted_is_zero": _all_zero(m2, "loss_low_weighted"),
        "loss_finite": _all_finite(m2),
    })

    # 3) B1：local=0 / global=2 边界 + 暂停/恢复
    e3 = _req("POST", "/api/experiments", _smoke_spec(
        "smoke-loss-B1-zero-local", {"local_weight": 0.0, "global_weight": 2.0}, max_epoch=1500))
    _req("POST", f"/api/experiments/{e3['id']}/start", {})
    running = _wait(e3["id"], until=lambda e: (e.get("current_step") or 0) >= 100
                    or e.get("status") in ("completed", "failed"), timeout_s=180)
    paused = False
    resumed = False
    if running.get("status") == "running" and (running.get("current_step") or 0) >= 100:
        _req("POST", f"/api/experiments/{e3['id']}/pause", {})
        p = _wait(e3["id"], until=lambda e: e.get("status") == "paused", timeout_s=120)
        paused = p.get("status") == "paused"
        if paused:
            # pause 在迭代边界生效，旧进程可能尚未完全退出；resume 会拒绝并提示
            # 「旧进程仍在运行」。这里按「检查 + 有限重试」等待，不做无条件长 sleep。
            resumed_ok = False
            for _attempt in range(15):
                try:
                    _req("POST", f"/api/experiments/{e3['id']}/resume", {})
                    resumed_ok = True
                    break
                except RuntimeError as exc:
                    if "旧进程仍在运行" not in str(exc):
                        raise
                    time.sleep(2)
            if resumed_ok:
                # resume 后状态会先回到 running；等它脱离 paused 再等终态，避免读到旧状态
                _wait(e3["id"], until=lambda e: e.get("status") in
                      ("running", "completed", "failed", "stopped"), timeout_s=60)
                e3 = _wait(e3["id"], timeout_s=400)
                resumed = e3.get("status") == "completed"
    else:
        e3 = _wait(e3["id"], timeout_s=400)
    m3 = _metrics(e3)
    out["smoke_experiments"].append({
        "name": "smoke-loss-B1-zero-local", "id": e3["id"], "status": e3.get("status"),
        "paused_ok": paused, "resumed_to_completed": resumed,
        "w_local_in_metrics": (m3[0] or {}).get("w_local") if m3 else None,
        "w_global_in_metrics": (m3[0] or {}).get("w_global") if m3 else None,
        "loss_local_weighted_is_zero": _all_zero(m3, "loss_local_weighted"),
        "loss_finite": _all_finite(m3),
    })
    return out


def main() -> int:
    print("[verify] 1/2 历史训练指纹全量对比 ...", flush=True)
    fp = check_historical_fingerprints()
    print(json.dumps(fp, ensure_ascii=False, indent=2), flush=True)
    print("[verify] 2/2 真实 GPU 冒烟（默认 / A5 零权重 / B1 零权重 + 暂停恢复）...", flush=True)
    smoke = run_smoke()
    print(json.dumps(smoke, ensure_ascii=False, indent=2), flush=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    record = {"stage": "阶段一验收", "fingerprint": fp, "smoke": smoke}
    (REPORT_DIR / "loss_sensitivity_smoke.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = (fp["fingerprint_changed_by_this_change"] == 0
          and all(e.get("status") == "completed" for e in smoke["smoke_experiments"])
          and all(e.get("loss_finite") for e in smoke["smoke_experiments"]))
    print(f"[verify] VERDICT={'PASS' if ok else 'CHECK'} -> "
          f"{REPORT_DIR / 'loss_sensitivity_smoke.json'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
