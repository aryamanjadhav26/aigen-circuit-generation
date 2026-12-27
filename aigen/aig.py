"""And-Inverter Graph core: representation, exact simulation, AIGER I/O, metrics.

Conventions (identical to AIGER, used everywhere in this repo):

* Variable 0 is constant FALSE, variables 1..n are primary inputs (PI i is var i+1),
  variables n+1..n+G are AND gates in topological order.
* A literal is ``2*var + neg``. Literal 0 = FALSE, 1 = TRUE, ``2*(i+1)`` = PI i.
* Truth tables are Python ints with ``2**n`` bits. Bit ``r`` is the function value on
  row ``r``, where PI ``i`` takes value ``(r >> i) & 1``. This matches ABC's
  ``read_truth`` (hex printed most-significant-bit first).
* Depth (delay proxy) is the number of AND gates on the longest PI->PO path;
  inverters are free.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Tuple


def full_mask(n: int) -> int:
    return (1 << (1 << n)) - 1


def pi_table(i: int, n: int) -> int:
    """Truth table of PI i over n inputs."""
    t = 0
    for r in range(1 << n):
        if (r >> i) & 1:
            t |= 1 << r
    return t


_PI_CACHE: dict = {}


def pi_tables(n: int) -> List[int]:
    if n not in _PI_CACHE:
        _PI_CACHE[n] = [pi_table(i, n) for i in range(n)]
    return _PI_CACHE[n]


@dataclass
class AIG:
    n: int                                   # number of primary inputs
    gates: List[Tuple[int, int]] = field(default_factory=list)  # fan-in literals per AND
    outputs: List[int] = field(default_factory=list)            # output literals

    # ------------------------------------------------------------------ basics
    @property
    def num_gates(self) -> int:
        return len(self.gates)

    @property
    def m(self) -> int:
        return len(self.outputs)

    @property
    def num_vars(self) -> int:
        return 1 + self.n + len(self.gates)

    def gate_var(self, k: int) -> int:
        return self.n + 1 + k

    def add_and(self, a: int, b: int) -> int:
        """Append an AND gate and return its (positive) literal."""
        self.gates.append((a, b))
        return 2 * (self.n + len(self.gates))

    def copy(self) -> "AIG":
        return AIG(self.n, list(self.gates), list(self.outputs))

    def check_valid(self) -> None:
        """Raise ValueError unless every fan-in refers to a strictly earlier variable."""
        for k, (a, b) in enumerate(self.gates):
            v = self.gate_var(k)
            for lit in (a, b):
                if lit < 0 or (lit >> 1) >= v:
                    raise ValueError(f"gate {k} (var {v}) has illegal fan-in literal {lit}")
        for lit in self.outputs:
            if lit < 0 or (lit >> 1) >= self.num_vars:
                raise ValueError(f"illegal output literal {lit}")

    # -------------------------------------------------------------- simulation
    def simulate_vars(self) -> List[int]:
        """Truth table (int) of every variable, index = variable id."""
        mask = full_mask(self.n)
        vals = [0] + pi_tables(self.n) + [0] * len(self.gates)
        base = self.n + 1
        for k, (a, b) in enumerate(self.gates):
            va = vals[a >> 1] ^ (mask if a & 1 else 0)
            vb = vals[b >> 1] ^ (mask if b & 1 else 0)
            vals[base + k] = va & vb
        return vals

    def simulate(self) -> List[int]:
        """Truth table of every output."""
        mask = full_mask(self.n)
        vals = self.simulate_vars()
        return [vals[o >> 1] ^ (mask if o & 1 else 0) for o in self.outputs]

    # --------------------------------------------------------------- structure
    def live_gates(self) -> List[int]:
        """Indices (0-based) of gates in the transitive fan-in of some output."""
        live = [False] * len(self.gates)
        base = self.n + 1
        stack = [o >> 1 for o in self.outputs]
        while stack:
            v = stack.pop()
            if v >= base and not live[v - base]:
                live[v - base] = True
                a, b = self.gates[v - base]
                stack.append(a >> 1)
                stack.append(b >> 1)
        return [k for k, x in enumerate(live) if x]

    def prune(self) -> "AIG":
        """Remove dead gates (structure only; no logic optimization)."""
        keep = self.live_gates()
        remap = list(range(self.n + 1)) + [-1] * len(self.gates)
        out = AIG(self.n)
        base = self.n + 1
        for k in keep:
            a, b = self.gates[k]
            na = 2 * remap[a >> 1] + (a & 1)
            nb = 2 * remap[b >> 1] + (b & 1)
            lit = out.add_and(na, nb)
            remap[base + k] = lit >> 1
        out.outputs = [2 * remap[o >> 1] + (o & 1) for o in self.outputs]
        return out

    def levels(self) -> List[int]:
        """Level of every variable: 0 for constant/PIs, 1 + max(fan-in levels) for ANDs."""
        lev = [0] * self.num_vars
        base = self.n + 1
        for k, (a, b) in enumerate(self.gates):
            lev[base + k] = 1 + max(lev[a >> 1], lev[b >> 1])
        return lev

    def depth(self) -> int:
        """Number of ANDs on the longest path to any output (live logic only)."""
        lev = self.levels()
        return max((lev[o >> 1] for o in self.outputs), default=0)

    def size(self) -> int:
        """Number of live AND gates."""
        return len(self.live_gates())

    def stats(self) -> dict:
        return {"n": self.n, "m": self.m, "gates": self.num_gates,
                "size": self.size(), "depth": self.depth()}

    # ---------------------------------------------------------------- AIGER I/O
    def to_aag(self) -> str:
        """ASCII AIGER. Variables are already in AIGER order, so this is direct."""
        M = self.num_vars - 1
        lines = [f"aag {M} {self.n} 0 {self.m} {len(self.gates)}"]
        lines += [str(2 * (i + 1)) for i in range(self.n)]
        lines += [str(o) for o in self.outputs]
        for k, (a, b) in enumerate(self.gates):
            lhs = 2 * self.gate_var(k)
            hi, lo = max(a, b), min(a, b)
            lines.append(f"{lhs} {hi} {lo}")
        return "\n".join(lines) + "\n"

    def to_aig_binary(self) -> bytes:
        """Binary AIGER (requires gates in topological order, which we guarantee)."""
        M = self.num_vars - 1
        out = bytearray(f"aig {M} {self.n} 0 {self.m} {len(self.gates)}\n".encode())
        for o in self.outputs:
            out += f"{o}\n".encode()
        for k, (a, b) in enumerate(self.gates):
            lhs = 2 * self.gate_var(k)
            r0, r1 = max(a, b), min(a, b)
            for delta in (lhs - r0, r0 - r1):
                if delta < 0:
                    raise ValueError("binary AIGER requires fan-ins below the gate")
                while delta >= 0x80:
                    out.append((delta & 0x7F) | 0x80)
                    delta >>= 7
                out.append(delta)
        return bytes(out)

    def write(self, path: str) -> None:
        if str(path).endswith(".aag"):
            with open(path, "w") as f:
                f.write(self.to_aag())
        else:
            with open(path, "wb") as f:
                f.write(self.to_aig_binary())

    @staticmethod
    def read(path: str) -> "AIG":
        with open(path, "rb") as f:
            data = f.read()
        return AIG.from_aiger_bytes(data)

    @staticmethod
    def from_aiger_bytes(data: bytes) -> "AIG":
        nl = data.index(b"\n")
        header = data[:nl].decode().split()
        kind = header[0]
        M, I, Lt, O, A = (int(x) for x in header[1:6])
        if Lt != 0:
            raise ValueError("latches are not supported (combinational AIGs only)")
        if kind == "aag":
            return _parse_aag(data.decode(), M, I, O, A)
        if kind != "aig":
            raise ValueError(f"unknown AIGER header {header}")
        pos = nl + 1
        outputs = []
        for _ in range(O):
            e = data.index(b"\n", pos)
            outputs.append(int(data[pos:e]))
            pos = e + 1
        gates = []
        for k in range(A):
            lhs = 2 * (I + 1 + k)
            deltas = []
            for _ in range(2):
                x, shift = 0, 0
                while True:
                    byte = data[pos]
                    pos += 1
                    x |= (byte & 0x7F) << shift
                    if byte & 0x80 == 0:
                        break
                    shift += 7
                deltas.append(x)
            r0 = lhs - deltas[0]
            r1 = r0 - deltas[1]
            gates.append((r0, r1))
        return AIG(I, gates, outputs)


def _parse_aag(text: str, M: int, I: int, O: int, A: int) -> "AIG":
    lines = text.splitlines()
    ins = [int(x) for x in lines[1:1 + I]]
    outs = [int(x) for x in lines[1 + I:1 + I + O]]
    ands = [tuple(int(x) for x in ln.split()) for ln in lines[1 + I + O:1 + I + O + A]]
    # ASCII AIGER allows arbitrary variable numbering: remap to canonical order.
    var_map = {0: 0}
    for i, lit in enumerate(ins):
        var_map[lit >> 1] = i + 1
    defs = {lhs >> 1: (a, b) for lhs, a, b in ands}
    aig = AIG(I)

    def lit_of(lit: int) -> int:
        v = lit >> 1
        if v not in var_map:
            stack = [v]
            while stack:                       # iterative DFS to stay recursion-safe
                u = stack[-1]
                if u in var_map:
                    stack.pop()
                    continue
                a, b = defs[u]
                pend = [x >> 1 for x in (a, b) if (x >> 1) not in var_map]
                if pend:
                    stack.extend(pend)
                    continue
                stack.pop()
                na = 2 * var_map[a >> 1] + (a & 1)
                nb = 2 * var_map[b >> 1] + (b & 1)
                var_map[u] = aig.add_and(na, nb) >> 1
        return 2 * var_map[v] + (lit & 1)

    for lhs, _, _ in ands:
        lit_of(lhs)
    aig.outputs = [lit_of(o) for o in outs]
    return aig


# ------------------------------------------------------------------ helpers
def from_truth_constant_or_literal(tt: int, n: int):
    """Return a literal if ``tt`` is a constant or (negated) PI, else None."""
    mask = full_mask(n)
    if tt == 0:
        return 0
    if tt == mask:
        return 1
    for i, p in enumerate(pi_tables(n)):
        if tt == p:
            return 2 * (i + 1)
        if tt == p ^ mask:
            return 2 * (i + 1) + 1
    return None


def transform_npn(aig: AIG, perm: Sequence[int], in_neg: int, out_neg: Iterable[int]) -> AIG:
    """NPN-transform a circuit: g(x) = f(y) ^ out_neg with y[perm[i]] = x[i] ^ in_neg_i.

    The new circuit's PI ``i`` drives what used to be PI ``perm[i]``,
    complemented when bit ``i`` of ``in_neg`` is set; output ``j`` is complemented
    when ``out_neg[j]`` is truthy. Size and depth are unchanged.
    """
    n = aig.n
    lit_map = [0] * (n + 1)
    lit_map[0] = 0
    for i in range(n):
        old_var = perm[i] + 1
        lit_map[old_var] = 2 * (i + 1) + ((in_neg >> i) & 1)

    def m(lit: int) -> int:
        v = lit >> 1
        if v <= n:
            return lit_map[v] ^ (lit & 1)
        return lit
    gates = [(m(a), m(b)) for a, b in aig.gates]
    outs = [m(o) ^ (1 if neg else 0) for o, neg in zip(aig.outputs, out_neg)]
    return AIG(n, gates, outs)
