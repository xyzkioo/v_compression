"""模型压缩运行目录管理。"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping


def prepare_run_directory(config: Mapping[str, Any], requested: str | Path | None = None) -> Path:
    run = config.get("run") if isinstance(config.get("run"), Mapping) else {}
    root = Path(str(run.get("root", "model_compression/runs"))).expanduser().resolve()
    if requested:
        target = Path(str(requested)).expanduser()
        if not target.is_absolute():
            target = root / target
        target = target.resolve()
        target.mkdir(parents=True, exist_ok=False)
    elif not run.get("enabled", True):
        root.mkdir(parents=True, exist_ok=True)
        target = Path(tempfile.mkdtemp(prefix="adhoc-", dir=root))
    elif str(run.get("name", "auto")).lower() == "auto":
        root.mkdir(parents=True, exist_ok=True)
        index = 1
        while True:
            target = root / f"run{index}"
            try:
                target.mkdir()
                break
            except FileExistsError:
                index += 1
    else:
        target = root / str(run["name"])
        target.mkdir(parents=True, exist_ok=False)
    for category in ("structured_pruning", "unstructured_pruning", "distillation", "quantization", "multi_processing"):
        (target / "artifacts" / category).mkdir(parents=True, exist_ok=True)
    return target


def write_json(path: str | Path, value: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, prefix=f".{target.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


__all__ = ["prepare_run_directory", "write_json"]
