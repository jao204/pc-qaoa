"""Study orchestration using the existing circuit classes and shared optimizer."""
import copy
import json
from pathlib import Path
import resource
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from core import constraint_handler as ch
from core.penalty_qaoa import PenaltyQAOA
from core.penalty_heuristics import practical_penalties, PENALTY_METHODS
from core.optimization import make_adam_functions, optimize_resumable, TrainingInterrupted
from .storage import TaskStore, digest, write_json, write_pickle


def seed_for(seed, *parts):
    # Deliberately omit the competing loss/policy from initialization seeds.
    return int(digest([seed, *parts])[:8], 16)


def probability_metrics(probabilities, reference):
    probabilities = np.asarray(probabilities, dtype=float)
    mask = np.asarray(reference['feasible_mask'], dtype=bool)
    optimal = np.asarray(reference['optimal_indices'], dtype=int)
    p_f = float(probabilities[mask].sum())
    p_opt = float(probabilities[optimal].sum())
    values = np.asarray(reference['objective_values'])
    conditional_mean = float(probabilities[mask] @ values[mask] / p_f) if p_f else None
    spread = reference['f_max_feasible']-reference['f_star']
    quality = ((reference['f_max_feasible']-conditional_mean)/spread
               if spread and p_f else (1.0 if p_f else None))
    return dict(p_feasible=p_f, p_optimal=p_opt, conditional_objective=conditional_mean,
                conditional_quality=quality, weighted_quality=p_f*quality if p_f else 0.0)


def settings_b(instance, config):
    cfg = config['study_b']
    if 'multipliers' in cfg or cfg.get('methods') != list(PENALTY_METHODS):
        raise ValueError('Study B requires the five fixed methods, without multipliers')
    anchors = practical_penalties(np.asarray(instance['Q']),
        ch.parse_constraints(instance['constraints']), instance['feasible_point'])
    return [dict(id=name, rule=name, delta=anchors[name], selectable=True)
            for name in cfg['methods']]


def optimizer_phase(task, store, phase, cost, step, *, config, shape, steps,
                    restarts, lr, seed, args, previous=None, starting=None,
                    should_stop=lambda: False, zero_pad_first=True):
    active = task.get('optimizer')
    if active is not None and task.get('phase') != phase:
        raise ValueError('Checkpoint phase mismatch')
    task['phase'] = phase

    def checkpoint(state):
        task['optimizer'] = state
        store.save(task)
        store.status('running', phase=phase, restart=state['restart'], step=state['step'])

    result = optimize_resumable(cost, step, shape=shape, steps=steps,
        restarts=restarts, learning_rate=lr, seed=seed, args=args,
        previous=previous, starting=starting, state=active, zero_pad_first=zero_pad_first,
        checkpoint=checkpoint, checkpoint_steps=config['checkpoint_steps'],
        should_stop=should_stop)
    return result


def timing(result):
    return dict(compile_seconds=float(result['compile_seconds']),
                optimize_seconds=float(result['optimize_seconds']))


def run_b_instance(instance, config, directory, run_id, manifest_hash, should_stop):
    cfg = config['study_b']
    template = PenaltyQAOA(np.asarray(instance['Q']), instance['constraints'],
                          penalty=1.0, angle_strategy='QAOA', compile_on_init=False)
    cache = {}

    def functions(depth):
        if depth not in cache:
            solver = copy.copy(template)
            solver.n_layers = depth
            objective, probs_fn = solver.tuning_functions()
            cost, step = make_adam_functions(objective, cfg['learning_rate'])
            cache[depth] = cost, step, probs_fn
        return cache[depth]

    for setting in settings_b(instance, config):
        identity = digest([run_id, manifest_hash, instance['id'], setting])
        store = TaskStore(Path(directory)/'b'/instance['id']/setting['id'], identity)
        if (store.directory/'result.json').exists():
            existing = json.loads((store.directory/'result.json').read_text())
            if existing['identity'] != identity:
                raise ValueError('Completed task identity mismatch')
            continue
        task = store.load() or dict(depths=[], optimizer=None)
        try:
            for depth in range(len(task['depths'])+1, cfg['max_depth']+1):
                cost, step, probs_fn = functions(depth)
                previous = task['depths'][-1]['angles'] if task['depths'] else None
                args = (jnp.asarray(setting['delta']),)
                result = optimizer_phase(task, store, f'depth_{depth}', cost, step,
                    config=config, shape=(depth, 2), steps=cfg['steps'],
                    restarts=cfg['restarts'], lr=cfg['learning_rate'],
                    seed=seed_for(config['training_seed'], instance['id'], depth),
                    args=args, previous=previous, should_stop=should_stop)
                probabilities = np.asarray(probs_fn(result['best_angles'], *args))
                probabilities = np.clip(probabilities, 0, None)
                probabilities /= probabilities.sum()
                sample_seed = seed_for(config['sampling_seed'], instance['id'], setting['id'], depth)
                counts = np.random.default_rng(sample_seed).multinomial(cfg['shots'], probabilities)
                exact = probability_metrics(probabilities, instance)
                sampled = probability_metrics(counts/cfg['shots'], instance)
                row = dict(depth=depth, angles=result['best_angles'], loss=result['best_loss'],
                           history=result['history'], restarts=result['restart_results'],
                           counts=counts.tolist(), probabilities=probabilities.tolist(),
                           sampling_seed=sample_seed, shots=cfg['shots'],
                           **sampled, **{f'exact_{k}': v for k, v in exact.items()}, **timing(result))
                task['depths'].append(row)
                task['optimizer'] = None
                store.save(task)
                write_json(store.directory/'depths.json', task['depths'])
            final = task['depths'][-1]
            summary = dict(identity=identity, instance_id=instance['id'], condition=setting['id'],
                           **{k: v for k, v in setting.items() if k != 'id'},
                           n_x=instance['n_x'], regime=instance['regime'],
                           n_slack=template.n_slack, n_total=template.n_total,
                           depth=final['depth'], p_optimal=final['p_optimal'],
                           p_feasible=final['p_feasible'], exact_p_optimal=final['exact_p_optimal'],
                           exact_p_feasible=final['exact_p_feasible'],
                           compile_seconds=sum(r['compile_seconds'] for r in task['depths']),
                           optimize_seconds=sum(r['optimize_seconds'] for r in task['depths']),
                           process_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            write_json(store.directory/'result.json', summary)
            store.status('complete')
            print(f"B {instance['id']} {setting['id']}: P(opt)={final['p_optimal']:.4f} at p={final['depth']}", flush=True)
        except TrainingInterrupted:
            store.status('interrupted', phase=task.get('phase'))
            raise
        except Exception:
            store.status('failed', traceback=traceback.format_exc(), phase=task.get('phase'))
            raise
