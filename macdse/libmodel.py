# SPDX-License-Identifier: Apache-2.0
"""Generate Verilog simulation models from a Liberty file, so the gate-level
power flow works with any standard-cell library (no vendor models needed).

Supported: combinational cells (output `function`) and flip-flops (`ff` group
with clocked_on / next_state / clear / preset). Latches and tri-state cells are
rejected with a clear error.
"""
import re
from . import tools, fsutil

_cache = {}


def _load(path):
    if path not in _cache:
        t = fsutil.read_text(path, errors="replace")
        t = re.sub(r"/\*.*?\*/", "", t, flags=re.S)
        t = t.replace("\\\n", " ")
        _cache[path] = t
    return _cache[path]


def cell_names(path):
    return set(re.findall(r'\bcell\s*\(\s*"?([\w$.]+)"?\s*\)\s*\{', _load(path)))


def _block(text, open_idx):
    """Return the text between the brace at open_idx and its match."""
    depth, i, n = 0, open_idx, len(text)
    in_q = False
    while i < n:
        ch = text[i]
        if ch == '"':
            in_q = not in_q
        elif not in_q:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[open_idx + 1:i]
        i += 1
    raise tools.ToolError("unbalanced braces in liberty")


# ---- liberty boolean function -> Verilog expression -------------------------
def _tokens(expr):
    return re.findall(r"[A-Za-z_][\w$]*|\d+|[()!'&*|+^]", expr)


class _P:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def eat(self):
        v = self.peek(); self.i += 1; return v

    def or_(self):
        v = self.xor()
        while self.peek() in ("|", "+"):
            self.eat(); v = f"({v} | {self.xor()})"
        return v

    def xor(self):
        v = self.and_()
        while self.peek() == "^":
            self.eat(); v = f"({v} ^ {self.and_()})"
        return v

    def and_(self):
        v = self.un()
        while True:
            p = self.peek()
            if p in ("&", "*"):
                self.eat(); v = f"({v} & {self.un()})"
            elif p is not None and (p == "(" or p == "!" or re.match(r"[A-Za-z_\d]", p)):
                v = f"({v} & {self.un()})"          # implicit AND (space)
            else:
                return v

    def un(self):
        if self.peek() == "!":
            self.eat(); return f"(~{self.un()})"
        v = self.prim()
        while self.peek() == "'":
            self.eat(); v = f"(~{v})"
        return v

    def prim(self):
        p = self.eat()
        if p == "(":
            v = self.or_()
            if self.eat() != ")":
                raise tools.ToolError("bad liberty function (missing ')')")
            return v
        if p is None:
            raise tools.ToolError("bad liberty function (unexpected end)")
        return "1'b" + p if p in ("0", "1") else p


def to_verilog_expr(expr):
    p = _P(_tokens(expr))
    v = p.or_()
    if p.peek() is not None:
        raise tools.ToolError(f"cannot parse liberty function '{expr}'")
    return v


# ---- one cell -> Verilog module ---------------------------------------------
def cell_model(path, name):
    text = _load(path)
    m = re.search(r'\bcell\s*\(\s*"?%s"?\s*\)\s*\{' % re.escape(name), text)
    if not m:
        raise tools.ToolError(f"cell {name} not in liberty {path}")
    body = _block(text, m.end() - 1)
    if re.search(r"\blatch\s*\(", body):
        raise tools.ToolError(f"{name}: latch cells are not supported by the model generator")
    ins, outs = [], []
    for pm in re.finditer(r'\bpin\s*\(\s*"?([\w$\[\]]+)"?\s*\)\s*\{', body):
        pbody = _block(body, pm.end() - 1)
        d = re.search(r'\bdirection\s*:\s*"?(\w+)"?', pbody)
        direction = d.group(1) if d else "input"
        if direction == "input":
            ins.append(pm.group(1))
        elif direction in ("output",):
            if re.search(r"\bthree_state\s*:", pbody):
                raise tools.ToolError(f"{name}: tri-state outputs unsupported")
            f = re.search(r'(?<![\w])function\s*:\s*"([^"]*)"', pbody)
            outs.append((pm.group(1), f.group(1) if f else None))
        else:
            raise tools.ToolError(f"{name}: pin direction '{direction}' unsupported")
    lines = [f"module {name} ("]
    lines.append(",\n".join([f"    input {p}" for p in ins] + [f"    output {o}" for o, _ in outs]))
    lines.append(");")
    ff = re.search(r'\bff\s*\(\s*"?(\w+)"?\s*,\s*"?(\w+)"?\s*\)\s*\{', body)
    if ff:
        iq, iqn = ff.group(1), ff.group(2)
        fb = _block(body, ff.end() - 1)
        get = lambda k: (re.search(r'\b%s\s*:\s*"([^"]*)"' % k, fb) or [None, None])[1]
        clk, nxt, clr, pre = get("clocked_on"), get("next_state"), get("clear"), get("preset")
        if not clk or not nxt:
            raise tools.ToolError(f"{name}: ff group lacks clocked_on/next_state")
        edge = "negedge" if clk.strip().startswith("!") else "posedge"
        cexpr = clk.strip().lstrip("!").strip("() ")
        lines.append(f"  reg {iq};\n  wire {iqn} = ~{iq};")
        sens = f"{edge} {cexpr}"
        body_ = f"{iq} <= {to_verilog_expr(nxt)};"
        if clr or pre:
            lines.append(f"  wire _clr = {to_verilog_expr(clr) if clr else chr(49)+chr(39)+'b0'};")
            lines.append(f"  wire _pre = {to_verilog_expr(pre) if pre else chr(49)+chr(39)+'b0'};")
            sens += " or posedge _clr or posedge _pre"
            body_ = f"if (_clr) {iq} <= 1'b0; else if (_pre) {iq} <= 1'b1; else {iq} <= {to_verilog_expr(nxt)};"
        lines.append(f"  always @({sens}) {body_}")
    for o, f in outs:
        if f is None:
            raise tools.ToolError(f"{name}: output {o} has no function")
        lines.append(f"  assign {o} = {to_verilog_expr(f)};")
    lines.append("endmodule\n")
    return "\n".join(lines)


def models_for_netlist(liberty, netlist_text, out_path):
    """Write models for every liberty cell instantiated in the netlist."""
    names = cell_names(liberty)
    used = sorted({t for t in re.findall(r"[A-Za-z_][\w$]*", netlist_text) if t in names})
    if not used:
        raise tools.ToolError("netlist uses no cells from the liberty file")
    with open(out_path, "w") as f:
        f.write("// generated from liberty by macdse.libmodel; functional models only\n`timescale 1ns/1ps\n")
        for n in used:
            f.write(cell_model(liberty, n))
    return used
