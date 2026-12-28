"""Run the shared matrix testbench in the Vivado simulator and check outputs exactly."""
import os
import shutil
import subprocess

import numpy as np

from . import ROOT
from .rtlgen import latency, out_bits

VIVADO_BIN = os.environ.get("VIVADO_BIN", "/home/deer/Vitis_ai/2026.1/Vivado/bin")
TB = ROOT / "hw" / "tb" / "tb_matrix.v"


def tool(name):
    path = shutil.which(name) or os.path.join(VIVADO_BIN, name)
    return path


def write_inputs(x, path):
    with open(path, "w") as f:
        for v in x:
            f.write("".join(f"{int(e) & 0xFF:02x}" for e in v[::-1]) + "\n")


def write_weights(w, path):
    with open(path, "w") as f:
        for v in np.asarray(w).reshape(-1):
            f.write(f"{int(v) & 0xF:x}\n")


def read_outputs(path, rows, ow):
    out = []
    for line in open(path):
        line = line.strip()
        if not line or any(ch in line for ch in "xXzZ"):
            out.append(None)
            continue
        v = int(line, 16)
        row = []
        for r in range(rows):
            e = (v >> (r * ow)) & ((1 << ow) - 1)
            row.append(e - (1 << ow) if e >> (ow - 1) else e)
        out.append(row)
    return out


GLBL = os.path.join(os.path.dirname(VIVADO_BIN), "data", "verilog", "src", "glbl.v")


def simulate(design_file, top, w, x, workdir, general=False, netlist=False):
    """Simulate one design on input vectors x (n, cols). Returns y as written on every cycle.

    With netlist, design_file is a post-route funcsim netlist simulated with the UNISIM library.
    """
    rows, cols = w.shape
    ow = out_bits(cols)
    workdir.mkdir(parents=True, exist_ok=True)
    write_inputs(x, workdir / "x.hex")
    write_weights(w, workdir / "w.hex")
    defines = ["-d", f"DUT={top}"] + (["-d", "GENERAL"] if general else [])
    generics = [f"N_IN={cols}", f"N_OUT={rows}", f"OW={ow}", f"N_VEC={len(x)}"]
    run = lambda cmd: subprocess.run(cmd, cwd=workdir, check=True, capture_output=True, text=True)
    sources = [str(design_file), str(TB)] + ([GLBL] if netlist else [])
    tops = ["tb_matrix"] + (["glbl", "-L", "unisims_ver"] if netlist else [])
    run([tool("xvlog"), *defines, *sources])
    run([tool("xelab"), "-O3", *tops, "-s", "sim", "-timescale", "1ns/1ps",
         *[a for g in generics for a in ("-generic_top", g)]])
    run([tool("xsim"), "sim", "-R"])
    return read_outputs(workdir / "y.hex", rows, ow)


def check(design_file, top, w, x, workdir, general=False, netlist=False):
    """Compare every output with W x. The latency is the cycle offset at which all outputs match."""
    ys = simulate(design_file, top, w, x, workdir, general, netlist)
    ref = x.astype(np.int64) @ np.asarray(w, dtype=np.int64).T
    best = None
    for lat in range(len(ys) - len(x) + 1):
        block = ys[lat:lat + len(x)]
        bad = sum(1 for b, r in zip(block, ref) if b is None or list(r) != b)
        if best is None or bad < best[1]:
            best = (lat, bad)
    lat, bad = best
    return {"latency": lat, "expected_latency": latency(w.shape[1]), "vectors": len(x), "mismatches": bad}
