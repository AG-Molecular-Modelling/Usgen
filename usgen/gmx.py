"""Thin wrapper to run GROMACS commands with logging and a dry-run mode."""
from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path


class GmxError(RuntimeError):
    pass


class Gmx:
    def __init__(self, exe: str = "gmx", dry_run: bool = False, logdir=None):
        self.exe = shlex.split(exe)
        self.dry_run = dry_run
        self.logdir = Path(logdir) if logdir else None

    def run(self, args, *, cwd, name: str, stdin: str | None = None, env: dict | None = None):
        cmd = self.exe + [str(a) for a in args]
        pretty = " ".join(shlex.quote(c) for c in cmd)
        if self.dry_run:
            print(f"[dry-run] (cd {cwd} && {pretty})")
            return
        log = None
        if self.logdir:
            self.logdir.mkdir(parents=True, exist_ok=True)
            log = self.logdir / f"{name}.log"
        fh = open(log, "a") if log else subprocess.DEVNULL
        try:
            if log:
                fh.write(f"$ {pretty}\n")
                fh.flush()
            kwargs = dict(cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT, env=env)
            if stdin is not None:
                proc = subprocess.run(cmd, input=stdin, text=True, **kwargs)
            else:
                proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, **kwargs)
        except FileNotFoundError as e:
            raise GmxError(f"cannot execute '{self.exe[0]}': {e}. Set run.gmx in the config.") from e
        finally:
            if log:
                fh.close()
        if proc.returncode != 0:
            tail = ""
            if log and log.exists():
                tail = "\n".join(log.read_text(errors="replace").splitlines()[-15:])
            raise GmxError(f"command failed (exit {proc.returncode}): {pretty}\n"
                           f"log: {log}\n{tail}")


def base_env() -> dict:
    return os.environ.copy()
