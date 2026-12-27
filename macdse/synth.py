# SPDX-License-Identifier: Apache-2.0
"""Yosys + abc synthesis of pe_param against a liberty file."""
import os, re
from . import tools, fsutil

RTL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rtl")


def synthesize(cfg, liberty, netlist_path, yosys=None):
    """Returns dict(area_um2, cells). Writes the mapped netlist to netlist_path."""
    stat = netlist_path + ".stat"
    script = f"""
read_verilog -sv {os.path.join(RTL_DIR, 'pe_param.v')}
chparam -set IN_W {cfg.IN_W} -set MUL {cfg.MUL} -set TRUNC {cfg.TRUNC} -set ACC_W {cfg.ACC_W} -set SAT {cfg.SAT} -set PSHIFT {cfg.PSHIFT} -set ROUND {cfg.ROUND} -set B_W {cfg.B_W} pe_param
synth -flatten -top pe_param
dfflibmap -liberty {liberty}
abc -liberty {liberty}
opt_clean -purge
write_verilog -noattr {netlist_path}
tee -o {stat} stat -liberty {liberty}
"""
    tools.run([tools.need("yosys", yosys), "-q", "-p", script])
    txt = fsutil.read_text(stat)
    m = re.search(r"Chip area for module.*?:\s*([0-9.]+)", txt)
    n = re.search(r"(\d+)\s+cells", txt)
    if not m:
        raise tools.ToolError("yosys produced no area (does the liberty define areas?)")
    return dict(area_um2=float(m.group(1)), cells=int(n.group(1)) if n else None)
