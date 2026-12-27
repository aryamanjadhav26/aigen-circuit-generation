"""Thin wrapper around the ABC binary (Berkeley logic synthesis).

The binary is resolved from ``$ABC_BIN``, then ``third_party/abc/abc`` inside the repo,
then ``abc`` on PATH. Build it with ``scripts/setup/build_abc.sh``.

All interaction is through files in a private temporary directory, and many functions
are processed in a single ABC process to amortise start-up cost.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .aig import AIG, full_mask

REPO_ROOT = Path(__file__).resolve().parents[1]

# Synthesis scripts. ``size`` is the GraphBench reference recipe; the delay-oriented
# scripts use level-aware rewriting / SOP balancing and are used to build
# depth-optimised references and for delay-aware repair.
SCRIPTS: Dict[str, str] = {
    "strash": "strash",
    "size": "strash; resyn2; resyn2; dc2; resyn2rs; resyn2",          # GraphBench recipe
    "resyn2": "strash; resyn2",
    "resyn2rs": "strash; resyn2rs",
    "compress2rs": "strash; compress2rs",
    "deepsyn": "strash; &get -n; &deepsyn -T 1; &put",                 # 1 s per function
    "delay": "strash; resyn2; &get -n; &dch; &if -g; &syn2; &if -g; &put; balance",
    "delay_sop": "strash; &get -n; &st; &sopb; &dsdb; &synch2; &if -g; &st; &put; balance",
}


class ABCError(RuntimeError):
    pass


def abc_bin() -> str:
    cand = [os.environ.get("ABC_BIN"), str(REPO_ROOT / "third_party" / "abc" / "abc"),
            shutil.which("abc"), shutil.which("berkeley-abc")]
    for c in cand:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise ABCError("ABC binary not found. Run scripts/setup/build_abc.sh or set ABC_BIN.")


def abc_rc() -> Optional[str]:
    """Alias file defining resyn2, resyn2rs, compress2, ... (copied from the ABC source)."""
    for c in (os.environ.get("ABC_RC"), str(REPO_ROOT / "third_party" / "abc" / "abc.rc"),
              os.path.join(os.path.dirname(abc_bin()), "abc.rc")):
        if c and os.path.isfile(c):
            return c
    return None


def have_abc() -> bool:
    try:
        abc_bin()
        return True
    except ABCError:
        return False


def run_abc(script: str, cwd: str, timeout: Optional[float] = None) -> str:
    """Run an ABC command script (``;`` or newline separated) and return stdout."""
    script_path = os.path.join(cwd, "run.abc")
    rc = abc_rc()
    with open(script_path, "w") as f:
        if rc:
            f.write(f"source -s {rc}\n")
        f.write(script.replace(";", "\n") + "\nquit\n")
    res = subprocess.run([abc_bin(), "-f", script_path], cwd=cwd, capture_output=True,
                         text=True, timeout=timeout)
    out = res.stdout + res.stderr
    if res.returncode != 0 or "Error" in out or "error:" in out.lower():
        raise ABCError(f"ABC failed (rc={res.returncode}):\n{out[-2000:]}")
    return out


def write_pla(path: str, tts: Sequence[int], n: int) -> None:
    """Fully specified PLA: one row per input assignment. Column i of the input
    string is PI i, so row r is written as bits (r>>0)&1, (r>>1)&1, ..."""
    m = len(tts)
    lines = [f".i {n}", f".o {m}", ".type fr", f".p {1 << n}"]
    for r in range(1 << n):
        ins = "".join(str((r >> i) & 1) for i in range(n))
        outs = "".join(str((t >> r) & 1) for t in tts)
        lines.append(f"{ins} {outs}")
    lines.append(".e")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def synthesize(tables: Sequence[Sequence[int]], n: int, script: str = "size",
               timeout: Optional[float] = None) -> List[AIG]:
    """Synthesise one AIG per multi-output truth table with a named or literal script.

    ``tables[k]`` is the list of output truth tables (ints) for function k.
    """
    body = SCRIPTS.get(script, script)
    with tempfile.TemporaryDirectory(prefix="aigen_abc_") as d:
        cmds = []
        for k, tts in enumerate(tables):
            write_pla(os.path.join(d, f"f{k}.pla"), tts, n)
            cmds.append(f"read_pla f{k}.pla; {body}; strash; write_aiger -s g{k}.aig")
        run_abc("\n".join(cmds), d, timeout=timeout)
        out = []
        for k, tts in enumerate(tables):
            aig = AIG.read(os.path.join(d, f"g{k}.aig"))
            if aig.n != n:
                raise ABCError(f"ABC changed PI count for function {k}: {aig.n} != {n}")
            got = aig.simulate()
            if got != list(tts):
                raise ABCError(f"ABC result for function {k} does not match its truth table")
            out.append(aig)
        return out


def optimize(aigs: Sequence[AIG], script: str = "size", timeout: Optional[float] = None) -> List[AIG]:
    """Run an ABC script on existing AIGs (e.g. post-generation clean-up / resynthesis)."""
    body = SCRIPTS.get(script, script)
    with tempfile.TemporaryDirectory(prefix="aigen_abc_") as d:
        cmds = []
        for k, a in enumerate(aigs):
            a.write(os.path.join(d, f"in{k}.aig"))
            cmds.append(f"read_aiger in{k}.aig; {body}; strash; write_aiger -s out{k}.aig")
        run_abc("\n".join(cmds), d, timeout=timeout)
        return [AIG.read(os.path.join(d, f"out{k}.aig")) for k in range(len(aigs))]


def cec(aig: AIG, tts: Sequence[int], timeout: Optional[float] = None) -> bool:
    """Independent equivalence check of ``aig`` against target truth tables using ABC."""
    with tempfile.TemporaryDirectory(prefix="aigen_abc_") as d:
        aig.write(os.path.join(d, "c.aig"))
        write_pla(os.path.join(d, "t.pla"), tts, aig.n)
        out = run_abc("read_pla t.pla; strash; cec -n c.aig", d, timeout=timeout)
        if re.search(r"Networks are equivalent", out):
            return True
        if re.search(r"Networks are NOT EQUIVALENT|are not equivalent", out, re.I):
            return False
        raise ABCError(f"could not parse cec output:\n{out[-1000:]}")


def cec_many(aigs: Sequence[AIG], tts: Sequence[int], timeout: Optional[float] = None) -> int:
    """Check many single-output circuits against their tables in one ABC process. Returns how many ABC
    called equivalent, and raises if ABC called any of them different."""
    with tempfile.TemporaryDirectory(prefix="aigen_abc_") as d:
        cmds = []
        for k, (a, t) in enumerate(zip(aigs, tts)):
            a.write(os.path.join(d, f"c{k}.aig"))
            write_pla(os.path.join(d, f"t{k}.pla"), [t], a.n)
            cmds.append(f"read_pla t{k}.pla; strash; cec -n c{k}.aig")
        out = run_abc("\n".join(cmds), d, timeout=timeout)
    if re.search(r"NOT EQUIVALENT|are not equivalent", out, re.I):
        raise ABCError(f"ABC found a circuit that differs from its table:\n{out[-1000:]}")
    return len(re.findall(r"Networks are equivalent", out))


def abc_print_stats(aig: AIG) -> dict:
    """ABC's own and/lev counts, used to cross-check our size/depth metrics."""
    with tempfile.TemporaryDirectory(prefix="aigen_abc_") as d:
        aig.write(os.path.join(d, "c.aig"))
        out = run_abc("read_aiger c.aig; strash; print_stats", d)
    m_and = re.search(r"and\s*=\s*(\d+)", out)
    m_lev = re.search(r"lev\s*=\s*(\d+)", out)
    return {"and": int(m_and.group(1)) if m_and else None,
            "lev": int(m_lev.group(1)) if m_lev else None}
