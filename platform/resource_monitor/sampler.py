"""GPU / CPU / 内存采样器。

优先用 pynvml（低开销）；不可用时退回 nvidia-smi 调用。
所有数值都来自真实查询，采样失败时写 null 并在 UI 上标注「无数据」，
绝不用估算值冒充。
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

from checkpoint_manager.store import append_jsonl


def _smi_query() -> dict | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [
                exe,
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return None
        gpus = []
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "util_percent": float(parts[2]),
                    "mem_used_mb": float(parts[3]),
                    "mem_total_mb": float(parts[4]),
                    "temp_c": float(parts[5]) if parts[5] not in ("N/A", "[N/A]") else None,
                    "power_w": float(parts[6]) if len(parts) > 6 and parts[6] not in ("N/A", "[N/A]") else None,
                }
            )
        return {"source": "nvidia-smi", "gpus": gpus}
    except (subprocess.SubprocessError, ValueError, OSError):
        return None


def query_gpus() -> dict:
    try:
        import pynvml

        pynvml.nvmlInit()
        gpus = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
            try:
                temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            except Exception:  # noqa: BLE001
                temp = None
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
            except Exception:  # noqa: BLE001
                power = None
            gpus.append(
                {
                    "index": i,
                    "name": name,
                    "util_percent": float(util.gpu),
                    "mem_used_mb": mem.used / 1024 / 1024,
                    "mem_total_mb": mem.total / 1024 / 1024,
                    "temp_c": temp,
                    "power_w": power,
                }
            )
        return {"source": "pynvml", "gpus": gpus}
    except Exception:  # noqa: BLE001
        fallback = _smi_query()
        return fallback or {"source": "unavailable", "gpus": []}


def query_cpu() -> dict:
    try:
        import psutil

        return {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_used_mb": psutil.virtual_memory().used / 1024 / 1024,
            "ram_total_mb": psutil.virtual_memory().total / 1024 / 1024,
        }
    except Exception:  # noqa: BLE001
        return {"cpu_percent": None, "ram_used_mb": None, "ram_total_mb": None}


class ResourceSampler(threading.Thread):
    """实验进程内的后台采样线程，1s 一次写入 resource.jsonl。"""

    def __init__(self, out_path: Path, interval: float = 1.0):
        super().__init__(daemon=True)
        self.out_path = Path(out_path)
        self.interval = interval
        self._stop = threading.Event()
        self.latest: dict = {}
        self.peak_mem_mb: float = 0.0

    def run(self) -> None:
        while not self._stop.is_set():
            payload = {"ts": time.time(), **query_cpu()}
            gpu = query_gpus()
            payload["gpu"] = gpu["gpus"][0] if gpu["gpus"] else None
            if payload["gpu"]:
                self.peak_mem_mb = max(self.peak_mem_mb, payload["gpu"]["mem_used_mb"])
            self.latest = payload
            try:
                append_jsonl(self.out_path, payload)
            except OSError:
                pass
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()
