"""Blocks with exact specifications (docs/DESIGN_NOTE.md §1; E099, E100).

A table over n inputs, split on its top inputs x_k .. x_{n-1}, falls into 2^(n-k) blocks over x_0 .. x_{k-1}. Because
PI i = (r >> i) & 1, block j is the contiguous run of rows j*2^k .. (j+1)*2^k - 1, and its top inputs take the bits of
j. Each block's specification is fully determined by the parent (no don't-cares for this split). Code assembles the
blocks with a mux tree on the top inputs; gates are reused by function in either polarity (``Builder``), so blocks
that compute the same function share it.
"""
from __future__ import annotations

from typing import List, Sequence

from .aig import AIG
from .eval.constructions import Builder


def block_tables(t: int, n: int, k: int) -> List[int]:
    """The 2^(n-k) block tables (over k inputs) of table ``t`` over n inputs, block j = top inputs equal to j."""
    R = 1 << k
    mask = (1 << R) - 1
    return [(t >> (R * j)) & mask for j in range(1 << (n - k))]


def _copy_into(b: Builder, c: AIG, sig: list):
    """Copy circuit ``c`` into builder ``b``; ``sig`` holds the builder signal of var 0 .. c.n. Returns output signal."""
    sig = list(sig)

    def lit(l):
        s = sig[l >> 1]
        return b.inv(s) if l & 1 else s

    for x, y in c.gates:
        sig.append(b.and_(lit(x), lit(y)))
    return lit(c.outputs[0])


def restrict_top(aig: AIG, values: Sequence[int]) -> AIG:
    """``aig`` with its top inputs fixed (x_{n-len(values)} .. x_{n-1} = values), as a circuit over the remaining
    inputs: constants propagated, gates reused by function, only live gates. One output."""
    k = aig.n - len(values)
    b = Builder(k)
    sig = [b.const(False)] + [b.pi(i) for i in range(k)] + [b.const(bool(v)) for v in values]
    out = _copy_into(b, aig, sig)
    b.aig.outputs = [out[0]]
    return b.aig.prune()


def block_refs(aig: AIG, k: int) -> List[AIG]:
    """The parent circuit restricted to each block (block j: top inputs = bits of j)."""
    m = aig.n - k
    return [restrict_top(aig, [(j >> i) & 1 for i in range(m)]) for j in range(1 << m)]


def assemble(n: int, k: int, blocks: Sequence[AIG]) -> AIG:
    """Parent circuit over n inputs from 2^(n-k) block circuits over x_0 .. x_{k-1} (block j answers when the top
    inputs equal j), by a mux tree on x_k first, then x_{k+1}, ...; gates reused by function; only live gates."""
    if len(blocks) != 1 << (n - k):
        raise ValueError(f"need {1 << (n - k)} blocks, got {len(blocks)}")
    b = Builder(n)
    base = [b.const(False)] + [b.pi(i) for i in range(k)]
    level = [_copy_into(b, c, base) for c in blocks]
    for i in range(k, n):
        s = b.pi(i)
        level = [b.mux(s, level[2 * j + 1], level[2 * j]) for j in range(len(level) // 2)]
    b.aig.outputs = [level[0][0]]
    return b.aig.prune()


def raw_size(n: int, k: int, blocks: Sequence[AIG]) -> int:
    """Gates without any sharing: every block's own gates plus three per mux."""
    return sum(c.num_gates for c in blocks) + 3 * ((1 << (n - k)) - 1)


def library_split(t: int, n: int, lib: dict, leaf_circuit) -> AIG:
    """Non-learned baseline: split down to 4-input blocks, each the optimal-size circuit of its NPN class
    (``scripts/prepare_leaf_refs.py``: ``leaf_circuit(table, lib)``), assembled as above. At n = 6 this is E098's recipe."""
    return assemble(n, 4, [leaf_circuit(g, lib) for g in block_tables(t, n, 4)])
