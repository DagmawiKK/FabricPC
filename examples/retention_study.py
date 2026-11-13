"""Run a fresh, paired V2 retention matrix; checkpoints and JSONL are auditable.

The importance gate is a reference heuristic, not a published-method reproduction.
Run --help for budgets. Related Shakespeare blocks remain a companion diagnostic.
"""

import argparse
import gc
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fabricpc import setup_jax
from fabricpc.core.inference import InferenceSGDNormClip
from fabricpc.experiments.continual_data import (
    controlled_tasks,
    corpus_tasks,
    TaskBatches,
)
from fabricpc.graph_initialization import initialize_params
from fabricpc.models import create_deep_transformer
from fabricpc.training import train
from fabricpc.training.replay import (
    SelfReplay,
    HardTargets,
    TeacherTargets,
    ReplayContext,
    _digest,
    _predict,
    _write_cache,
)
from fabricpc.training.retention import estimate_importance, importance_gate


def matrix(ratios):
    arms = [("baseline", False, 0.0, "hard"), ("gate-only", True, 0.0, "hard")]
    for r in sorted(set(ratios) - {0.0}):
        for gate in (False, True):
            for target in ("hard", "teacher"):
                arms.append(
                    (
                        f'{"gate" if gate else "replay"}-{target}-r{100*r:g}',
                        gate,
                        r,
                        target,
                    )
                )
    return arms


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def predictor(structure):
    return jax.jit(
        lambda p, x: _predict(p, structure, x, jax.random.PRNGKey(0), "backprop")
    )


def score(params, tasks, predict, args, split="test"):
    results, masks = {}, {}
    for task in tasks:
        losses, ntp_losses, correct, exact = [], [], [], []
        for x, y in TaskBatches(
            task, split, args.batch_size, max_eval=args.eval_examples
        ):
            p = np.asarray(predict(params, jnp.asarray(x)))
            start = task.answer_index
            truth = np.take_along_axis(p, y[..., None], -1).squeeze(-1)
            ntp_losses.extend((-np.log(np.clip(truth, 1e-7, 1))).ravel())
            losses.extend((-np.log(np.clip(truth[:, start:], 1e-7, 1))).ravel())
            hits = p.argmax(-1)[:, start:] == y[:, start:]
            correct.extend(hits.ravel())
            if task.answer_index:
                tokens = x.copy()
                tokens[:, start + 1 :] = 0
                generated = []
                for pos in range(start, task.seq_len):
                    token = np.asarray(predict(params, jnp.asarray(tokens)))[
                        :, pos
                    ].argmax(-1)
                    generated.append(token)
                    if pos + 1 < task.seq_len:
                        tokens[:, pos + 1] = token
                exact.extend((np.stack(generated, 1) == y[:, start:]).all(1))
        results[task.name] = {
            "cross_entropy": float(np.mean(losses)),
            "ntp_cross_entropy": float(np.mean(ntp_losses)),
            "accuracy": float(np.mean(correct)),
            "exact_match": float(np.mean(exact)) if exact else None,
        }
        masks[task.name] = np.asarray(exact if exact else correct, bool)
    return results, masks


def run_case(
    args,
    tasks,
    vocab,
    tokenizer,
    structure,
    predict,
    seed,
    regime,
    arm,
    directory,
    warmups,
    same_task=False,
):
    name, gated, ratio, target = arm
    directory.mkdir(parents=True, exist_ok=True)
    key = jax.random.PRNGKey(seed)
    params = initialize_params(structure, key)
    importance = jax.tree_util.tree_map(jnp.zeros_like, params)
    references, reports = {}, []
    for index, task in enumerate(tasks):
        previous_params = params
        training_task = tasks[0] if same_task else task
        algorithm = (
            "backprop"
            if regime == "bp" or (regime == "hybrid" and index == 0)
            else "pc"
        )
        before, _ = score(params, tasks, predict, args)
        steps = args.first_steps if index == 0 else args.steps
        warm_key = (seed, algorithm)
        started = time.perf_counter()
        prepared = None
        exposure = {"current_tokens": 0, "replay_tokens": 0}
        if index == 0 and warm_key in warmups:
            params, importance, original_report, references = warmups[warm_key]
            params = jax.tree_util.tree_map(jnp.copy, params)
            importance = jax.tree_util.tree_map(jnp.copy, importance)
            references = dict(references)
            report = {
                **original_report,
                "source": "shared-fresh-study-warmup",
                "charged_training_seconds": 0.0,
            }
        else:
            loader = TaskBatches(
                training_task, "train", args.batch_size, seed=seed + index, steps=steps
            )
            if index and ratio:
                prepared = SelfReplay(
                    fraction=ratio,
                    max_windows=args.replay_windows,
                    targets=TeacherTargets() if target == "teacher" else HardTargets(),
                    cache_dir=args.output / "cache",
                    max_token_fraction=args.max_token_fraction,
                    deduplicate=True,
                ).prepare(
                    teacher_params=params,
                    structure=structure,
                    context=ReplayContext(
                        f"transition-{index}",
                        tokenizer,
                        (
                            tuple(t.start_id for t in tasks[:index])
                            if task.answer_index
                            else (tasks[0].start_id,)
                        ),
                    ),
                    rng_key=jax.random.fold_in(key, 1000 + index),
                )
                loader = prepared.mix(loader)
            lr = args.bp_lr if algorithm == "backprop" else args.pc_lr
            optimizer = optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.1))
            if index and gated:
                optimizer = optax.chain(
                    optimizer,
                    importance_gate(params, importance, strength=args.gate_strength),
                )
            validation_trace = []
            training_trace = []

            def callback(ctx):
                mask = np.asarray(
                    ctx.batch.get("replay_mask", np.zeros(args.batch_size, bool))
                )
                exposure["replay_tokens"] += int(mask.sum()) * task.seq_len
                exposure["current_tokens"] += (
                    int(ctx.batch["x"].size) - int(mask.sum()) * task.seq_len
                )
                if not all(np.isfinite(v) for v in ctx.metrics.values()):
                    raise ValueError("nonfinite training metric")
                if ctx.step == 1 or ctx.step % 50 == 0:
                    training_trace.append(
                        {"step": ctx.step, "metrics": ctx.metrics, **exposure}
                    )
                if ctx.step in (1, 8, 32) or ctx.step % args.eval_every == 0:
                    scores, _ = score(
                        ctx.params, tasks[: index + 1], predict, args, "validation"
                    )
                    validation_trace.append({"step": ctx.step, "scores": scores})
                    print(
                        json.dumps(
                            {
                                "case": str(directory),
                                "stage": index + 1,
                                "step": ctx.step,
                                "validation": scores,
                            }
                        ),
                        flush=True,
                    )

            training_started = time.perf_counter()
            result = train(
                params,
                structure,
                loader,
                optimizer,
                {"num_epochs": 1},
                jax.random.fold_in(key, 100 + index),
                algorithm=algorithm,
                verbose=False,
                iter_callback=callback,
            )
            params = result.params
            update_block_seconds = time.perf_counter() - training_started
            assert result.step == steps
            calibration_start = time.perf_counter()
            calibration = TaskBatches(
                training_task,
                "train",
                args.batch_size,
                seed=seed + 2000 + index,
                steps=args.importance_batches,
            )
            current, used = estimate_importance(
                params,
                structure,
                calibration,
                jax.random.fold_in(key, 2000 + index),
                algorithm=algorithm,
                batches=args.importance_batches,
            )
            importance = jax.tree_util.tree_map(lambda a, b: a + b, importance, current)
            calibration_seconds = time.perf_counter() - calibration_start
            after, masks = score(params, tasks, predict, args)
            if training_task.name not in references:
                references = {
                    **references,
                    training_task.name: masks[training_task.name],
                }
            retention = {
                t: {
                    "initially_correct": int(m.sum()),
                    "fraction_retained": float(masks[t][m].mean()) if m.any() else None,
                }
                for t, m in references.items()
            }
            gate_stats = None
            if index and gated:
                st = result.opt_state[1]
                gate_stats = {
                    "fraction_attenuated": float(
                        st.attenuated / jnp.maximum(st.coordinates, 1)
                    ),
                    "applied_to_proposed_rms": float(
                        jnp.sqrt(
                            st.applied_squared_norm
                            / jnp.maximum(st.proposed_squared_norm, 1e-30)
                        )
                    ),
                }
            report = {
                "stage": index + 1,
                "training_task": training_task.name,
                "algorithm": algorithm,
                "source": "trained",
                "updates": result.step,
                "learning_rate": lr,
                "optimizer_reset": True,
                "before": before,
                "after": after,
                "retention": retention,
                "parameter_distance_from_previous": float(
                    jnp.sqrt(
                        sum(
                            jnp.sum(jnp.square(a - b))
                            for a, b in zip(
                                jax.tree_util.tree_leaves(params),
                                jax.tree_util.tree_leaves(previous_params),
                            )
                        )
                    )
                ),
                **exposure,
                "replay": dict(prepared.stats) if prepared else {},
                "calibration_batches": used,
                "calibration_seconds": calibration_seconds,
                "update_block_seconds_including_validation": update_block_seconds,
                "gate": gate_stats,
                "validation_trace": validation_trace,
                "training_trace": training_trace,
                "charged_training_seconds": time.perf_counter() - started,
            }
            if index == 0:
                warmups[warm_key] = (
                    jax.tree_util.tree_map(jnp.copy, params),
                    jax.tree_util.tree_map(jnp.copy, importance),
                    report,
                    dict(references),
                )
        leaves = [np.asarray(a) for a in jax.tree_util.tree_leaves(params)]
        imp = [np.asarray(a) for a in jax.tree_util.tree_leaves(importance)]
        if not all(np.isfinite(a).all() for a in leaves + imp):
            raise ValueError("nonfinite checkpoint")
        identity = hashlib.sha256(
            json.dumps(
                {
                    "seed": seed,
                    "regime": regime,
                    "arm": arm,
                    "stage": index + 1,
                    "tasks": [t.identity() for t in tasks],
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        path = directory / f"stage-{index+1:02}.npz"
        _write_cache(path, identity, leaves + imp)
        report["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report["parameter_digest"] = _digest(leaves)
        report["previous_parameter_digest"] = _digest(
            jax.tree_util.tree_leaves(previous_params)
        )
        reports.append(report)
        save_json(directory / "stages.json", reports)
        print(
            json.dumps(
                {
                    "case": str(directory),
                    "stage": index + 1,
                    "algorithm": algorithm,
                    "scores": report["after"],
                }
            ),
            flush=True,
        )
    accuracy_key = "exact_match" if tasks[0].answer_index else "accuracy"
    old = [tasks[0].name] if same_task else [t.name for t in tasks[:-1]]
    final = reports[-1]["after"]
    learned = {
        t.name: reports[i]["after"][t.name][accuracy_key]
        for i, t in enumerate(tasks)
        if not same_task or i == 0
    }
    forgetting = np.mean(
        [
            max(r["after"][t][accuracy_key] for r in reports[i:])
            - final[t][accuracy_key]
            for i, t in enumerate(old)
        ]
    )
    summary = {
        "seed": seed,
        "regime": regime,
        "condition": name,
        "gate": gated,
        "fraction": ratio,
        "targets": target,
        "old_accuracy": float(np.mean([final[t][accuracy_key] for t in old])),
        "final_accuracy": float(np.mean([final[t.name][accuracy_key] for t in tasks])),
        "old_ce": float(np.mean([final[t]["cross_entropy"] for t in old])),
        "new_accuracy": final[tasks[-1].name][accuracy_key],
        "new_ce": final[tasks[-1].name]["cross_entropy"],
        "acquisition": (
            float(
                np.mean(
                    [
                        r["after"][t.name][accuracy_key]
                        - r["before"][t.name][accuracy_key]
                        for r, t in zip(reports, tasks)
                    ]
                )
            )
            if not same_task
            else None
        ),
        "forgetting": float(forgetting),
        "backward_transfer": float(
            np.mean([final[t][accuracy_key] - learned[t] for t in old])
        ),
        "learned_accuracy": learned,
        "weak_acquisition": any(v < args.min_acquisition for v in learned.values()),
        "costs": {
            "charged_seconds": sum(r["charged_training_seconds"] for r in reports),
            "current_prediction_positions": sum(r["current_tokens"] for r in reports),
            "replay_prediction_positions": sum(r["replay_tokens"] for r in reports),
            "generation_seconds": sum(
                r["replay"].get("generation_seconds", 0.0) for r in reports
            ),
            "scoring_seconds": sum(
                r["replay"].get("scoring_seconds", 0.0) for r in reports
            ),
            "calibration_seconds_including_shared_warmup": sum(
                r["calibration_seconds"] for r in reports
            ),
            "max_replay_array_bytes": max(
                r["replay"].get("array_bytes", 0) for r in reports
            ),
        },
    }
    summary["control"] = same_task
    return summary


def verified_complete(directory):
    """Skip only complete trajectories whose stage files still match digests."""
    if not (directory / "complete.json").exists():
        return False
    summary = json.loads((directory / "complete.json").read_text())
    if "benchmark" not in summary:
        return False
    stages = json.loads((directory / "stages.json").read_text())
    if len(stages) != summary.get("stage_count"):
        raise ValueError(f"completed trajectory has missing stage reports: {directory}")
    for stage in stages:
        path = directory / f"stage-{stage['stage']:02}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != stage["checkpoint_sha256"]:
            raise ValueError(f"completed checkpoint changed: {path}")
    return True


def report_all(output):
    rows = [
        json.loads(p.read_text())
        for p in output.glob("*/*/s*/*/complete.json")
        if verified_complete(p.parent)
    ]
    groups = {}
    for row in rows:
        if row.get("control"):
            continue
        group = (row["benchmark"], row["regime"], row["condition"])
        groups.setdefault(group, []).append(row)
    aggregate = []
    for (benchmark, regime, condition), values in groups.items():
        item = {
            "benchmark": benchmark,
            "regime": regime,
            "condition": condition,
            "seeds": len(values),
        }
        for metric in (
            "old_accuracy",
            "final_accuracy",
            "old_ce",
            "new_accuracy",
            "new_ce",
            "acquisition",
            "forgetting",
            "backward_transfer",
        ):
            a = np.array([v[metric] for v in values])
            item[metric] = {
                "mean": float(a.mean()),
                "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
            }
        base = {v["seed"]: v for v in groups.get((benchmark, regime, "baseline"), [])}
        delta = np.array(
            [
                v["old_accuracy"] - base[v["seed"]]["old_accuracy"]
                for v in values
                if v["seed"] in base
            ]
        )
        ci = None
        if len(delta) > 1:
            from scipy.stats import t

            error = float(
                t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta))
            )
            ci = [float(delta.mean() - error), float(delta.mean() + error)]
        item["paired_old_accuracy_difference"] = {
            "n": len(delta),
            "mean": float(delta.mean()) if len(delta) else None,
            "ci95_unadjusted": ci,
        }
        item["weak_acquisition_runs"] = sum(v["weak_acquisition"] for v in values)
        aggregate.append(item)
    failures = [
        str(p.relative_to(output)) for p in output.glob("*/*/s*/*/failure.json")
    ]
    config = json.loads((output / "configuration.json").read_text())
    expected = (
        (len(matrix(config["ratios"])) + 1)
        * len(config["regimes"])
        * len(config["seeds"])
        * len(config["benchmarks"])
    )
    save_json(
        output / "summary.json",
        {
            "completed": len(rows),
            "expected": expected,
            "incomplete": len(rows) != expected or bool(failures),
            "controls": [r for r in rows if r.get("control")],
            "unique_cache_storage_bytes": sum(
                p.stat().st_size for p in (output / "cache").glob("*.npz")
            ),
            "trajectory_results": rows,
            "failures": failures,
            "conditions": aggregate,
            "note": "One fixed task order. Intervals are across paired seeds, unadjusted for multiple comparisons. Weak acquisition is not successful retention.",
        },
    )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for benchmark in sorted({r["benchmark"] for r in rows}):
            fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout="constrained")
            for ax, regime in zip(axes, ("bp", "pc", "hybrid")):
                rr = sorted(
                    [
                        r
                        for r in aggregate
                        if r["benchmark"] == benchmark and r["regime"] == regime
                    ],
                    key=lambda r: r["condition"],
                )
                ax.bar(
                    range(len(rr)),
                    [r["old_accuracy"]["mean"] for r in rr],
                    yerr=[r["old_accuracy"]["sd"] or 0 for r in rr],
                    capsize=2,
                )
                ax.set_xticks(
                    range(len(rr)),
                    [r["condition"] for r in rr],
                    rotation=90,
                    fontsize=7,
                )
                ax.set_ylim(0, 1)
                ax.set_title(regime)
                ax.set_ylabel("Final old-task accuracy (mean ± SD)")
            fig.suptitle(benchmark + " retention matrix")
            fig.savefig(output / f"{benchmark}-retention.png", dpi=160)
            fig.savefig(output / f"{benchmark}-retention.pdf")
            plt.close(fig)
            fig, axes = plt.subplots(1, 3, figsize=(18, 6), layout="constrained")
            conditions = [a[0] for a in matrix(config["ratios"])]
            palette = plt.get_cmap("tab20")
            for ax, regime in zip(axes, ("bp", "pc", "hybrid")):
                for color, condition in enumerate(conditions + ["same-task-control"]):
                    trajectories = [
                        json.loads(
                            (
                                output
                                / benchmark
                                / regime
                                / f"s{r['seed']}"
                                / condition
                                / "stages.json"
                            ).read_text()
                        )
                        for r in rows
                        if r["benchmark"] == benchmark
                        and r["regime"] == regime
                        and r["condition"] == condition
                    ]
                    if not trajectories:
                        continue
                    first_task = next(iter(trajectories[0][0]["after"]))
                    ce = np.array(
                        [
                            [
                                stage["after"][first_task]["cross_entropy"]
                                for stage in stages
                            ]
                            for stages in trajectories
                        ]
                    )
                    x = np.arange(1, ce.shape[1] + 1)
                    mean = ce.mean(0)
                    sd = ce.std(0, ddof=1) if len(ce) > 1 else np.zeros_like(mean)
                    ax.plot(x, mean, label=condition, color=palette(color), marker=".")
                    ax.fill_between(
                        x, mean - sd, mean + sd, color=palette(color), alpha=0.1
                    )
                ax.set_title(regime)
                ax.set_xlabel("After training stage")
                ax.set_ylabel("Task 1 held-out CE (mean ± SD; lower is better)")
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncol=5, fontsize=7)
            fig.suptitle(benchmark + " first-task trajectory; control repeats task 1")
            fig.savefig(output / f"{benchmark}-task1-ce.png", dpi=160)
            fig.savefig(output / f"{benchmark}-task1-ce.pdf")
            plt.close(fig)
    except ImportError:
        print("Install matplotlib to render summary graphs; JSON report is complete.")
    return len(failures) or int(len(rows) != expected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--benchmarks",
        nargs="+",
        choices=["toy", "shakespeare"],
        default=["toy", "shakespeare"],
    )
    p.add_argument(
        "--regimes",
        nargs="+",
        choices=["bp", "pc", "hybrid"],
        default=["bp", "pc", "hybrid"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--ratios", nargs="+", type=float, default=[0, 0.1, 0.2, 0.4])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--first-steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--infer-steps", type=int, default=12)
    p.add_argument("--eta-infer", type=float, default=0.0174852165627398)
    p.add_argument("--bp-lr", type=float, default=0.0003)
    p.add_argument("--pc-lr", type=float, default=0.00012108621644524519)
    p.add_argument("--gate-strength", type=float, default=1.0)
    p.add_argument("--importance-batches", type=int, default=8)
    p.add_argument("--replay-windows", type=int, default=512)
    p.add_argument("--max-token-fraction", type=float, default=0.8)
    p.add_argument("--eval-examples", type=int, default=512)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--digits", type=int, default=3)
    p.add_argument("--train-examples", type=int, default=65536)
    p.add_argument("--min-acquisition", type=float, default=0.2)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    if (
        any(not np.isfinite(r) or not 0 <= r < 1 for r in args.ratios)
        or 0 not in args.ratios
    ):
        p.error("ratios must include zero and be finite in [0,1)")
    for field in (
        "steps",
        "first_steps",
        "batch_size",
        "width",
        "depth",
        "heads",
        "context",
        "infer_steps",
        "importance_batches",
        "replay_windows",
        "eval_examples",
        "eval_every",
        "train_examples",
    ):
        if getattr(args, field) < 1:
            p.error(field + " must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("seeds must be unique")
    if any(s < 0 or s > 2**31 - 1 for s in args.seeds):
        p.error("seeds must be nonnegative 31-bit integers")
    if len(set(args.benchmarks)) != len(args.benchmarks) or len(
        set(args.regimes)
    ) != len(args.regimes):
        p.error("benchmarks and regimes must be unique")
    if args.width % args.heads:
        p.error("width must be divisible by heads")
    if not 1 <= args.digits <= 4:
        p.error("digits must be in 1..4")
    for name in ("bp_lr", "pc_lr", "eta_infer"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            p.error(name + " must be finite and positive")
    if not np.isfinite(args.gate_strength) or args.gate_strength < 0:
        p.error("gate strength must be finite and nonnegative")
    if not 0 < args.max_token_fraction <= 1:
        p.error("max token fraction must be in (0,1]")
    if not 0 <= args.min_acquisition <= 1:
        p.error("min acquisition must be in [0,1]")
    arms = matrix(args.ratios) + [("same-task-control", False, 0.0, "hard")]
    count = len(arms) * len(args.regimes) * len(args.seeds) * len(args.benchmarks)
    print(
        f"{len(arms)} arms × {len(args.regimes)} regimes × {len(args.seeds)} seeds × {len(args.benchmarks)} benchmarks = {count} trajectories",
        flush=True,
    )
    if args.plan:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        report_all(args.output)
        return
    setup_jax()
    config = {
        k: v
        for k, v in vars(args).items()
        if k not in ("output", "plan", "report_only")
    }
    config["protocol_version"] = 1
    config["commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    config["tracked_diff_sha256"] = hashlib.sha256(
        subprocess.check_output(["git", "diff", "HEAD"])
    ).hexdigest()
    config["versions"] = {
        n: version(n) for n in ("jax", "jaxlib", "numpy", "optax", "fabricpc")
    }
    config["devices"] = [
        {"platform": d.platform, "kind": d.device_kind, "id": d.id}
        for d in jax.devices()
    ]
    manifest_path = args.output / "configuration.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != json.loads(
        json.dumps(config)
    ):
        raise ValueError(
            "output already belongs to a different configuration; choose a fresh output"
        )
    save_json(manifest_path, config)
    import importlib.metadata

    save_json(
        args.output / "environment.json",
        {
            "devices": [str(d) for d in jax.devices()],
            "packages": {
                n: importlib.metadata.version(n)
                for n in ["jax", "jaxlib", "optax", "numpy", "fabricpc"]
            },
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        },
    )
    for benchmark in args.benchmarks:
        if benchmark == "toy":
            tasks, vocab, tokenizer = controlled_tasks(
                digits=args.digits,
                train_examples=args.train_examples,
                eval_examples=args.eval_examples,
            )
        else:
            from fabricpc.utils.data import CharDataLoader

            data = CharDataLoader(
                "train", seq_len=args.context, batch_size=args.batch_size
            )
            tokenizer = hashlib.sha256(
                json.dumps(data.char_to_idx, sort_keys=True).encode()
            ).hexdigest()
            tasks, _ = corpus_tasks(
                data.data, seq_len=args.context, vocabulary_id=tokenizer
            )
            vocab = data.vocab_size
        dataset_identity = {"vocab": vocab, "tasks": [t.identity() for t in tasks]}
        dataset_path = args.output / f"{benchmark}-data.json"
        if (
            dataset_path.exists()
            and json.loads(dataset_path.read_text()) != dataset_identity
        ):
            raise ValueError("dataset changed; choose a fresh output directory")
        save_json(dataset_path, dataset_identity)
        structure = create_deep_transformer(
            depth=args.depth,
            embed_dim=args.width,
            num_heads=args.heads,
            mlp_dim=4 * args.width,
            seq_len=tasks[0].seq_len,
            vocab_size=vocab,
            inference=InferenceSGDNormClip(
                eta_infer=args.eta_infer,
                infer_steps=args.infer_steps,
                max_norm=5.0,
                latent_decay=0.0,
            ),
            weight_init={"type": "normal", "std": 0.015166293102182283},
        )
        predict = predictor(structure)
        warmups = {}
        for seed in args.seeds:
            for regime in args.regimes:
                for arm in arms:
                    directory = args.output / benchmark / regime / f"s{seed}" / arm[0]
                    if verified_complete(directory):
                        continue
                    try:
                        summary = run_case(
                            args,
                            tasks,
                            vocab,
                            tokenizer,
                            structure,
                            predict,
                            seed,
                            regime,
                            arm,
                            directory,
                            warmups,
                            same_task=arm[0] == "same-task-control",
                        )
                        summary["benchmark"] = benchmark
                        summary["stage_count"] = len(tasks)
                        save_json(directory / "complete.json", summary)
                        (directory / "failure.json").unlink(missing_ok=True)
                    except Exception as exc:
                        directory.mkdir(parents=True, exist_ok=True)
                        save_json(
                            directory / "failure.json",
                            {"error": str(exc), "traceback": traceback.format_exc()},
                        )
                        print("FAILED", str(directory), str(exc), flush=True)
                    finally:
                        # Bound executable/constant retention across hundreds of
                        # independently anchored gates. Warmup arrays remain live.
                        jax.clear_caches()
                        gc.collect()
    failures = report_all(args.output)
    if failures:
        raise SystemExit(f"{failures} failed conditions; inspect summary.json")


if __name__ == "__main__":
    main()
