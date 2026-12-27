"""E048–E053: detached one-transition credit and immutable, resumable context banks.

No sampler changes: banks observe the inputs to the existing sampler's network calls.
All auxiliary work has an isolated RNG scope, including dropout-free gradient passes.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import time

import numpy as np
import torch

from ..eval import manifest as M
from ..model.train import Interrupted, atomic_save, stop_requested
from .flow import corrupt, fix_reward, masked_logits, sample
from .grid import allowed_mask, count_since, count_snapshot, fill_free_cells, rewire_gains, simulate

MODES = ('none', 'reference_local', 'rollout_local', 'rollout_transition')
CODE = ('aigen/graph/transition.py', 'aigen/graph/train.py', 'aigen/graph/flow.py',
        'aigen/graph/reward.py', 'aigen/graph/grid.py', 'aigen/graph/net.py', 'aigen/graph/evaluate.py',
        'aigen/graph/directo_layers.py', 'aigen/model/train.py', 'aigen/model/train_data.py',
        'aigen/layered.py', 'aigen/aig.py', 'aigen/data/store.py', 'aigen/eval/manifest.py',
        'aigen/eval/evaluate.py', 'aigen/eval/analysis.py', 'aigen/eval/cohorts.py',
        'scripts/reward_decision.py', 'scripts/seed_decision.py',
        'scripts/run_experiment.py', 'scripts/pace/checks.py', 'scripts/transition_preflight.py',
        'scripts/transition_decision.py', 'scripts/transition_mechanisms.py')


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


@contextmanager
def isolated(seed):
    from .train import rng_state, set_rng_state
    state = rng_state()
    try:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2**32))
        yield
    finally:
        set_rng_state(state)


def key(seed, update, stream=0):
    return int((1000003 * seed + 9176 * update + 7919 * stream + 101) % (2**63 - 1))


def probabilities(logits, allowed):
    # Preserve float64 for exhaustive numerical checks; production uses FP32 softmax.
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    return logits.to(dtype).masked_fill(~allowed, -1e9).softmax(-1)


def transition_context(p, x, q, generator=None):
    """Exact independent keep/resample law. q may vary across examples."""
    with torch.no_grad():
        draw = torch.multinomial(p.detach().flatten(0, 1), 1, generator=generator).reshape(x.shape)
        replace = torch.rand(x.shape, device=x.device, generator=generator) < q[:, None]
        return torch.where(replace, draw, x)


def conditional_surrogate(spec, p, context, cell_on, tt, q):
    with torch.no_grad():
        gains, wrong = rewire_gains(spec, context, cell_on, tt)
    rows = tt.shape[-1] * tt.shape[-2]
    variables = 2 * cell_on.sum((1, 2)) + spec.grid.m
    value = q * (p[..., :gains.shape[-1]] * gains.to(p.dtype) / rows).sum((1, 2)) / variables
    return value, 1 - wrong.to(p.dtype) / rows


def transition_reward(spec, logits, allowed, x, cell_on, tt, q, samples=4, generator=None):
    if samples < 1 or not bool(((q >= 0) & (q <= 1)).all()):
        raise ValueError('invalid transition samples or q')
    p = probabilities(logits, allowed)
    terms, accuracies = [], []
    for _ in range(samples):
        y = transition_context(p, x, q, generator)
        term, accuracy = conditional_surrogate(spec, p, y, cell_on, tt, q)
        terms.append(term)
        accuracies.append(accuracy)
    with torch.no_grad():
        _, out, _ = simulate(spec, x, cell_on)
        accuracy = torch.stack(accuracies).mean(0)
        before = 1 - (out ^ tt).sum((1, 2)).float() / (tt.shape[-1] * tt.shape[-2])
    return torch.stack(terms).mean(), {'transition_accuracy': float(accuracy.mean()),
                                     'transition_gain': float((accuracy-before).mean())}


def fitting_identities(rs, meta):
    """One row per distinct truth table; row indices alone are not identities."""
    from .train import WireBatches
    fitting = WireBatches(rs, meta, 1, False, 0).idx
    _, first = np.unique(np.asarray(rs.tt)[fitting].reshape(len(fitting), -1), axis=0, return_index=True)
    return fitting[np.sort(first)]


def capture(net, spec, meta, tt, cell_on, budget, times, generator):
    records = {}
    counter = [0]
    def before(_net, args, kwargs):
        k = counter[0]
        counter[0] += 1
        if k in times:
            g = kwargs.get('guess')
            if g is None:
                raise ValueError('captured time must have previous feedback')
            records[k] = {'x': args[1].detach().cpu().clone(), 'guess': g.detach().cpu().clone()}
    hook = net.register_forward_pre_hook(before, with_kwargs=True)
    try:
        sample(net, spec, cell_on, tt, budget, meta['grid_mode'], meta['prev_rule'],
               steps=meta['steps'], generator=generator)
    finally:
        hook.remove()
    if set(records) != set(times):
        raise ValueError('incomplete trajectory capture')
    return records


class Bank:
    """One immutable snapshot, deterministic parts, atomic complete manifest.

    Parts are restart units. An interrupted trajectory is regenerated using the same
    snapshot and part key. The caller saves optimizer/RNG before entering a refresh.
    """
    def __init__(self, root, net, spec, meta, rs, rows, seed, refresh, settings, binding):
        from .train import build_from_ckpt, collate, first_pass_guess, make_example, meta_grid
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        device = next(net.parameters()).device
        want = {'binding': binding, 'rows': [int(i) for i in rows], 'seed': int(seed),
                'refresh': int(refresh), 'settings': settings, 'network_sha': M.state_digest(net.state_dict()),
                'targets_sha': M.table_digest(rs.tt[rows]), 'meta': meta}
        mp = self.root / 'request.json'
        if mp.exists():
            if json.loads(mp.read_text()) != want:
                raise M.ManifestMismatch(f'bank request differs: {self.root}')
        else:
            save_json(mp, want)
        sp = self.root / 'snapshot.pt'
        if not sp.exists():
            atomic_save({'model': net.state_dict(), 'meta': meta, 'net_cfg': net.cfg.to_dict()}, str(sp))
        snapshot = torch.load(sp, map_location=device, weights_only=False)
        if M.state_digest(snapshot['model']) != want['network_sha']:
            raise M.ManifestMismatch('bank snapshot changed')
        complete = self.root / 'complete.json'
        with isolated(key(seed, refresh, 3)):
            behavior = build_from_ckpt(snapshot, device)
            size, trajectories = settings.get('part_targets', 8), settings['trajectories']
            parts = []
            total_counts, calls, batched_calls, seconds, peak_cuda = {}, 0, 0, 0., 0
            for start in range(0, len(rows), size):
                path = self.root / f'part_{start:05d}.pt'
                if not path.exists():
                    if stop_requested():
                        raise Interrupted(f'bank interrupted before {path}')
                    t0, count0 = time.perf_counter(), count_snapshot()
                    forward_count = [0, 0]
                    def count(_module, args):
                        forward_count[0] += len(args[1])
                        forward_count[1] += 1
                    hook = behavior.register_forward_pre_hook(count)
                    part_seed = key(seed, refresh, 100 + start)
                    with isolated(part_seed), torch.no_grad():
                        ids = np.repeat(rows[start:start+size], trajectories)
                        rng = np.random.default_rng(part_seed)
                        references = settings.get('reference_contexts', True)
                        if references:
                            batch = collate([make_example(rs, int(i), meta_grid(meta), meta, rng, False,
                                                           budget=meta['L']) for i in ids])
                        else:
                            batch = {'cell_on': torch.ones(len(ids), meta['L'], meta['W'], dtype=torch.bool),
                                     'tt': torch.tensor(rs.tt[ids], dtype=torch.bool),
                                     'budget': torch.full((len(ids),), meta['L'], dtype=torch.long)}
                        batch = {k: v.to(device) for k, v in batch.items()}
                        on, tt, budget = batch['cell_on'], batch['tt'], batch['budget']
                        allowed = allowed_mask(spec, on, meta['grid_mode'], meta['prev_rule'])
                        gen = torch.Generator(device=device).manual_seed(part_seed)
                        rolled = capture(behavior, spec, meta, tt, on, budget, settings['times'], gen)
                        records = {}
                        for k in settings['times']:
                            ref = {}
                            if references:
                                x1, _ = fill_free_cells(spec, batch['x1'], allowed)
                                t = torch.full((len(ids),), k/meta['steps'], device=device)
                                x = corrupt(x1, allowed, t)
                                passes = int(torch.randint(1, settings.get('sc_passes_max', 3)+1, (1,)))
                                guess, _, _ = first_pass_guess(behavior, spec, x, on, tt, t, budget, allowed, 1., passes)
                                ref = {'ref_x': x.cpu(), 'ref_guess': guess.cpu()}
                            records[k] = {**rolled[k], **ref,
                                          'tt': tt.cpu(), 'cell_on': on.cpu(), 'budget': budget.cpu(),
                                          'rows': torch.tensor(ids)}
                    hook.remove()
                    atomic_save({'records': records, 'key': part_seed, 'counts': count_since(count0),
                                 'network_examples': forward_count[0], 'batched_forwards': forward_count[1],
                                 'peak_cuda_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
                                 'seconds': time.perf_counter()-t0}, str(path))
                    print(f'[transition bank] {self.root}: targets {min(start+size,len(rows))}/{len(rows)}', flush=True)
                part = torch.load(path, map_location='cpu', weights_only=False)
                if part['key'] != key(seed, refresh, 100 + start):
                    raise M.ManifestMismatch('bank part random key differs')
                parts.append({'name': path.name, 'sha': M.file_digest(path)})
                calls += part['network_examples']
                batched_calls += part['batched_forwards']
                peak_cuda = max(peak_cuda, part['peak_cuda_bytes'])
                seconds += part['seconds']
                for name, value in part['counts'].items():
                    total_counts[name] = total_counts.get(name, 0) + value
            manifest = {'request_sha': M.config_digest(want), 'snapshot_sha': M.file_digest(sp), 'parts': parts,
                        'counts': total_counts, 'network_examples': calls, 'batched_forwards': batched_calls,
                        'seconds': seconds, 'peak_cuda_bytes': peak_cuda}
            if complete.exists() and json.loads(complete.read_text()) != manifest:
                raise M.ManifestMismatch('bank completion digest differs')
            if not complete.exists():
                save_json(complete, manifest)
        self.sha = M.config_digest(manifest)
        self.manifest = manifest
        loaded = [torch.load(self.root / p['name'], map_location='cpu', weights_only=False)['records'] for p in parts]
        self.data = {k: {field: torch.cat([p[k][field] for p in loaded]) for field in loaded[0][k]}
                     for k in settings['times']}
        self.times, self.seed, self.refresh = settings['times'], seed, refresh

    def batch(self, update, count, device, time_index=None):
        rng = np.random.default_rng(key(self.seed, update, 7))
        rows = []
        for b in range(count):
            k = self.times[(count*update+b) % len(self.times) if time_index is None else time_index]
            data = self.data[k]
            i = int(rng.integers(len(data['x'])))
            rows.append({**{f: a[i] for f, a in data.items()}, 'k': torch.tensor(k)})
        return {f: torch.stack([r[f] for r in rows]).to(device) for f in rows[0]}


def auxiliary_terms(net, spec, meta, batch, samples, generator, return_context=False):
    was_training = net.training
    net.eval()
    try:
        allowed = allowed_mask(spec, batch['cell_on'], meta['grid_mode'], meta['prev_rule'])
        t = batch['k'].float() / meta['steps']
        logits = []
        for prefix in ('ref_', ''):
            with torch.autocast(t.device.type, dtype=torch.bfloat16, enabled=t.device.type == 'cuda'):
                logits.append(net(spec, batch[prefix+'x'], batch['cell_on'], batch['tt'], t,
                                  batch['budget'], guess=batch[prefix+'guess']))
        local = [fix_reward(spec, lg, allowed, batch[prefix+'guess'], batch['cell_on'], batch['tt']).mean()
                 for lg, prefix in zip(logits, ('ref_', ''))]
        trans, stats = transition_reward(spec, logits[1], allowed, batch['x'], batch['cell_on'], batch['tt'],
                                         1./(meta['steps']-batch['k']), samples, generator)
        stats.update(aux_reference_local=float(local[0].detach()), aux_rollout_local=float(local[1].detach()),
                     aux_transition_surrogate=float(trans.detach()))
        with torch.no_grad():
            p = probabilities(logits[1], allowed)
            entropy = -(p*p.clamp_min(1e-30).log()).sum(-1).mean(-1)
            _, out, _ = simulate(spec, masked_logits(logits[1], allowed).argmax(-1), batch['cell_on'])
            error = (out ^ batch['tt']).sum((1, 2)).float()
            for k in sorted(set(batch['k'].tolist())):
                use = batch['k'] == k
                stats[f'aux_entropy_k{k}'] = float(entropy[use].mean())
                stats[f'aux_wrong_k{k}'] = float(error[use].mean())
        terms = dict(zip(MODES[1:], (*local, trans)))
        if return_context:
            return terms, stats, (logits[1], allowed)
        return terms, stats
    finally:
        net.train(was_training)


def flat_gradient(loss, parameters):
    parameters = list(parameters)
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().float().flatten()
                      for p, g in zip(parameters, grads)])


def ready_for(cfg, rs):
    """Gate is revalidated on every launch, including completed-checkpoint reuse."""
    path = Path(cfg['transition']['ready'])
    ready = json.loads(path.read_text())
    content = {k: v for k, v in ready.items() if k != 'sha'}
    if ready.get('sha') != M.config_digest(content):
        raise M.ManifestMismatch('E048 ready digest invalid')
    if ready['code_sha'] != M.code_digest(CODE):
        raise M.ManifestMismatch('scientific code changed after E048')
    if ready['protocol_sha'] != M.code_digest(('experiments/transition_plan.yaml',
            'docs/transition_experiments_2026-11-09.md', 'experiments/E053_transition_comparison/config.yaml',
            'experiments/transition_pipeline.yaml')):
        raise M.ManifestMismatch('protocol changed after E048')
    if ready['data_sha'] != M.array_digest(np.asarray(rs.tt).astype(bool), np.asarray(rs.gates),
                                         np.asarray(rs.num_gates), np.asarray(rs.outs)):
        raise M.ManifestMismatch('training data changed after E048')
    parent = ready['parents'][str(cfg['seed'])]
    if M.file_digest(cfg['init_checkpoint']) != parent:
        raise M.ManifestMismatch('E044 parent differs from E048')
    if M.config_digest(cfg) not in ready['training_cfg_shas']:
        raise M.ManifestMismatch('training config was not calibrated')
    return ready


class Auxiliary:
    def __init__(self, cfg, rs, root, ready, saved=None):
        self.cfg, self.rs, self.ready = cfg, rs, ready
        self.settings = ready['bank_settings']
        self.root = Path(root)
        self.bank = None
        self.state = saved or {}

    def ensure(self, net, spec, meta, step):
        refresh = step // self.cfg['transition']['refresh_every'] * self.cfg['transition']['refresh_every']
        if self.bank is not None and self.bank.refresh == refresh:
            return
        rows = np.asarray(self.ready['eligible_rows'])
        rng = np.random.default_rng(key(self.cfg['seed'], refresh, 2))
        chosen = rng.choice(rows, self.settings['targets'], replace=False)
        folder = self.root / f'refresh_{refresh:06d}'
        # Mid-window resume must load the boundary snapshot, never current weights.
        with isolated(key(self.cfg['seed'], refresh, 1)):
            behavior = net
            if step != refresh:
                from .train import build_from_ckpt
                snapshot = torch.load(folder/'snapshot.pt', map_location=next(net.parameters()).device, weights_only=False)
                behavior = build_from_ckpt(snapshot, next(net.parameters()).device)
            self.bank = Bank(folder, behavior, spec, meta, self.rs, chosen, self.cfg['seed'], refresh,
                             self.settings, {'ready_sha': self.ready['sha']})
        if step != refresh and (self.state.get('bank_sha') != self.bank.sha or
                                self.state.get('next_auxiliary_position') != step*self.cfg['transition']['batch_size']):
            raise M.ManifestMismatch('checkpoint does not bind the active bank/position')
        self.state = {'bank_sha': self.bank.sha, 'snapshot_sha': self.bank.manifest['snapshot_sha'],
                      'refresh': refresh, 'next_auxiliary_position': step*self.cfg['transition']['batch_size']}

    def loss(self, net, spec, meta, step, anchor, anchor_components=None):
        device = next(net.parameters()).device
        with isolated(key(self.cfg['seed'], step, 5)):
            batch = self.bank.batch(step, self.cfg['transition']['batch_size'], device)
            generator = torch.Generator(device=device).manual_seed(key(self.cfg['seed'], step, 6))
            terms, stats = auxiliary_terms(net, spec, meta, batch, self.cfg['transition']['samples'], generator)
            if not all(bool(torch.isfinite(term)) for term in terms.values()):
                raise FloatingPointError('nonfinite auxiliary reward')
            mode = self.cfg['transition']['mode']
            weight = self.ready['beta'] if mode == 'rollout_transition' else self.ready['alpha']
            extra = -weight*terms[mode] if mode != 'none' else None
            if step % self.cfg['gradient_every'] == 0:
                base = flat_gradient(anchor, net.parameters())
                components = {name: flat_gradient(value, net.parameters())
                              for name,value in (anchor_components or {}).items()}
                for name, term in terms.items():
                    w = self.ready['beta'] if name == 'rollout_transition' else self.ready['alpha']
                    grad = flat_gradient(-w*term, net.parameters())
                    if not torch.isfinite(base).all() or not torch.isfinite(grad).all():
                        raise FloatingPointError('nonfinite auxiliary diagnostic gradient')
                    stats[f'{name}_weighted_grad_norm'] = float(grad.norm())
                    stats[f'{name}_anchor_grad_cosine'] = float(torch.dot(base, grad)/(base.norm()*grad.norm()).clamp_min(1e-30))
                    for component, vector in components.items():
                        if not torch.isfinite(vector).all():
                            raise FloatingPointError('nonfinite anchor component gradient')
                        stats[f'{name}_{component}_grad_cosine'] = float(torch.dot(vector,grad)/(vector.norm()*grad.norm()).clamp_min(1e-30))
            self.state['next_auxiliary_position'] = (step+1)*self.cfg['transition']['batch_size']
            return anchor if extra is None else anchor+extra, stats
