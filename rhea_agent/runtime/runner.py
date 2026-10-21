"""子进程执行器：在指定工作目录运行原流水线脚本，带超时控制。

所有模块级脚本（NanoInd_EDS_merge / Data_preprocessing /
calc_db_descriptors 等）的 ``../data``、``../configs`` 路径相对 CWD 解析，
因此通过 ``cwd=<runroot>/codes_for_rhea`` 即可把运行重定向到影子目录或生产目录，
原脚本零改动。
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


class ScriptTimeoutError(TimeoutError):
    """脚本执行超时。"""


class ScriptExecutionError(RuntimeError):
    """脚本非零退出。"""

    def __init__(self, script: str, returncode: int, stderr_tail: str):
        super().__init__(
            f"{script} 退出码 {returncode}\nstderr 尾部:\n{stderr_tail}")
        self.returncode = returncode
        self.stderr_tail = stderr_tail


@dataclass
class ScriptOutcome:
    script: str
    returncode: int
    duration_s: float
    stdout_tail: str
    stderr_tail: str


def run_script(script_path: str | Path, cwd: str | Path,
               args: list[str] | None = None, timeout_s: int = 600,
               extra_env: dict[str, str] | None = None) -> ScriptOutcome:
    """运行脚本并返回结果。

    Parameters:
        script_path: 脚本文件名或绝对路径（通常在 cwd 下）。
        cwd: 子进程工作目录（决定 ``../data`` 等相对路径的解析）。
        args: 附加命令行参数。
        timeout_s: 超时秒数，超时抛 ScriptTimeoutError。
        extra_env: 追加环境变量。

    Raises:
        ScriptTimeoutError: 超时。
        ScriptExecutionError: 非零退出。
    """
    import time
    env = dict(os.environ)
    # 强制 UTF-8 输出与非交互绘图后端，避免 GBK 控制台编码错误与 plt.show() 阻塞
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("MPLBACKEND", "Agg")
    if extra_env:
        env.update(extra_env)

    cmd = [sys.executable, str(script_path)] + list(args or [])
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd, cwd=str(cwd), env=env, timeout=timeout_s,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        raise ScriptTimeoutError(
            f"{script_path} 超过 {timeout_s}s 超时被终止") from exc
    duration = time.monotonic() - t0

    outcome = ScriptOutcome(
        script=str(script_path), returncode=proc.returncode,
        duration_s=duration,
        stdout_tail=(proc.stdout or "")[-3000:],
        stderr_tail=(proc.stderr or "")[-3000:],
    )
    if proc.returncode != 0:
        raise ScriptExecutionError(str(script_path), proc.returncode,
                                   outcome.stderr_tail)
    return outcome
