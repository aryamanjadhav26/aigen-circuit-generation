# AIGen: drafting logic circuits with a generative model

Can a model look at a truth table and draft the circuit? This repository is my part of a three-person Georgia Tech project
(fall 2026) that combines a diffusion-style model with classical logic synthesis.

[Project paper](https://aryamanjadhav26.github.io/assets/reports/aigen-paper.pdf) · [Write-up](https://aryamanjadhav26.github.io/projects/aigen/)

The circuits are And-Inverter Graphs: networks of two-input AND gates and inverters, which chip design tools use as their working
format.

## How it works

1. **Draft.** Start from random wiring and revise every connection at once, over many small steps (discrete flow matching).
2. **Check.** Simulate the draft on every input. Tell the model which rows are wrong and what each possible rewire would fix.
3. **Complete.** Split the function into smaller ones, reuse the correct parts of the draft, and build the rest exactly.
4. **Shrink.** Hand the result to ABC, a standard logic-synthesis tool.

The model proposes and exact methods guarantee. A circuit that is 99% right is still the wrong circuit.

## Results

**The team's pipeline**, average AND gates over 1,000 test functions per size:

| Inputs | Ours | Same ABC script alone |
| --- | ---: | ---: |
| 6 | 27.69 | 28.55 |
| 7 | 53.59 | 61.29 |
| 8 | 100.53 | 129.81 |

The circuits are smaller but slightly deeper. On six inputs, ABC's slowest search still wins when given up to an hour per circuit.

**My study**, in this separate implementation, asked what the model really learns:

- **It is good at well-defined gaps.** With the rest of the circuit fixed, it restored the two layers nearest the output in 82.5% of cases.
  A simple wire search managed 6.5%.
- **It leans on exact feedback.** Told what each rewire would fix, it matched 68–70% of truth-table rows on new functions. Without
  that, about 50%, which is a coin flip.
- **Good changes do not add up.** Changes worth 6.33 rows one at a time were worth 0.12 when applied together.

## Looking back

I started out asking the model for whole circuits, and it levelled off at about 75% of rows on functions it had not seen. That number changed the design.
A wire has no meaning by itself, so the model was being asked to guess details that only make sense together.

Splitting the function into exact sub-problems is a better division of work. In my last experiments, searching over how to split
saved 11–14% of the gates compared with a fixed rule, and every circuit was correct.

Next, I would let the model place small, optimized sub-circuits as single blocks: it chooses where a block goes and what it should compute,
and a verified library supplies the gates. The cost is flexibility, since a library can miss unusual circuits, so single gates should stay
available.

## Repository

| Folder | Contents |
| --- | --- |
| `aigen/graph` | The whole-circuit generator: model, sampling, feedback, training |
| `aigen/patch` | Repairing part of a circuit |
| `aigen/decompose.py`, `aigen/blocks.py` | Splitting a function into exact pieces |
| `aigen/eval` | Baselines and comparisons |
| `scripts`, `experiments` | The main experiments and their settings |
| `tests` | Checks for the core parts |

This is a cleaned copy of a larger research repository. Datasets, trained weights and most experiment logs are left out, so some comments
mention files that are not here. `scripts/setup` builds ABC and prepares the [GraphBench](https://arxiv.org/abs/2512.04475) data.

**Credits.** The team was Ramazan Semih Akgul, James Tham and me. The pipeline in the first table is the team's; the code here is from my
study. I worked with AI coding tools throughout. `directo_layers.py` comes from [DIRECTO](https://github.com/acarballocastro/DIRECTO)
and `abc.rc` from [ABC](https://github.com/berkeley-abc/abc), under the licenses in `third_party/licenses`.
