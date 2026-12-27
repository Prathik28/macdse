# SPDX-License-Identifier: Apache-2.0
"""OpenSTA report_power on a simulated VCD."""
import os, re
from . import tools


def report_power(liberty, netlist, vcd, workdir, clock_mhz=20.0, sta=None):
    """Returns dict of powers in microwatts (internal, switching, leakage, total
    plus the sequential / combinational split)."""
    tcl = os.path.join(workdir, "power.tcl")
    with open(tcl, "w") as f:
        f.write(f"""read_liberty {liberty}
read_verilog {netlist}
link_design pe_param
create_clock -name clk -period {1000.0 / clock_mhz:.4f} [get_ports clk]
read_vcd -scope tb_pwr/dut {vcd}
report_power
exit
""")
    r = tools.run([tools.need("sta", sta), "-no_init", "-no_splash", tcl])
    out = r.stdout + r.stderr
    num = r"([-\d.e+]+)"
    row = lambda label: re.search(rf"^{label}\s+{num}\s+{num}\s+{num}\s+{num}", out, re.M)
    tot = row("Total")
    if not tot:
        raise tools.ToolError("could not parse OpenSTA power report:\n" + out[-600:])
    i, sw, lk, t = (float(g) * 1e6 for g in tot.groups())
    res = dict(p_internal_uW=i, p_switch_uW=sw, p_leak_uW=lk, p_total_uW=t)
    for key, lab in (("p_seq_uW", "Sequential"), ("p_comb_uW", "Combinational")):
        m = row(lab)
        res[key] = float(m.group(4)) * 1e6 if m else None
    return res
