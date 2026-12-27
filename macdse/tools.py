# SPDX-License-Identifier: Apache-2.0
"""Locate and run the external tools (yosys, iverilog, OpenSTA)."""
import os, shutil, subprocess


class ToolError(RuntimeError):
    pass


_ENV = {"yosys": "MACDSE_YOSYS", "iverilog": "MACDSE_IVERILOG", "vvp": "MACDSE_VVP", "sta": "MACDSE_STA"}
_NAMES = {"sta": ("sta", "opensta")}


def find_tool(name, explicit=None):
    """explicit path > $MACDSE_<TOOL> > PATH. Returns a path or None."""
    for cand in (explicit, os.environ.get(_ENV.get(name, ""))):
        if cand:
            p = shutil.which(cand) or (cand if os.path.isfile(cand) and os.access(cand, os.X_OK) else None)
            if not p:
                raise ToolError(f"{name}: '{cand}' is not an executable")
            return p
    for n in _NAMES.get(name, (name,)):
        p = shutil.which(n)
        if p:
            return p
    return None


def need(name, explicit=None):
    p = find_tool(name, explicit)
    if not p:
        raise ToolError(f"{name} not found; install it or set ${_ENV.get(name, name.upper())}")
    return p


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-15:])
        raise ToolError(f"{os.path.basename(cmd[0])} failed (exit {r.returncode}):\n{tail}")
    return r


def versions():
    out = {}
    for n in ("yosys", "iverilog", "sta"):
        p = find_tool(n)
        v = None
        if p:
            try:
                r = subprocess.run([p, "-V" if n != "sta" else "-version"], capture_output=True, text=True, timeout=10,
                                   input="exit\n" if n == "sta" else None)
                v = ((r.stdout or r.stderr).strip().splitlines() or [""])[0][:70]
            except Exception:
                v = "?"
        out[n] = (p, v)
    return out
