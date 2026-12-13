from __future__ import annotations

import runpy
import os
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from vtools_ui.standalone import configure


def _run_bundled_script(argv: list[str]) -> int | None:
    """Run a bundled tool script when the desktop app is frozen."""

    if not getattr(sys, "frozen", False) or len(argv) < 3 or argv[1] != "--run-script":
        return None
    script = Path(argv[2]).resolve()
    if not script.is_file():
        print(f"找不到打包任务脚本：{script}", file=sys.stderr)
        return 2
    sys.argv = [str(script), *argv[3:]]
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        print(str(exc.code), file=sys.stderr)
        return 1
    return 0


def _start(argv: list[str] | None) -> int:
    bundled_code = _run_bundled_script(sys.argv)
    if bundled_code is not None:
        return bundled_code
    from vtools_ui.webapp.server import run

    return run(argv)


def main(argv: list[str] | None = None) -> int:
    configure()
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return _start(argv)

    log_path = Path(os.environ["VTOOLS_USER_DATA"]).expanduser() / "logs" / "desktop.log"
    detail = str(log_path)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                return _start(argv)
            except Exception:
                traceback.print_exc()
    except OSError as error:
        detail = str(error)

    if sys.argv[1:2] != ["--run-script"]:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, f"v_compression 启动失败。\n\n{detail}", "v_compression", 0x10)
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
