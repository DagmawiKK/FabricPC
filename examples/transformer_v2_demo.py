"""
FabricPC Transformer V2 Execution Script

Trains the decomposed PC Transformer model on the Tiny Shakespeare dataset,
evaluates its performance, and generates sample text using temperature sampling.

Architecture (each transformer block decomposed into separate PC nodes)::

    input ──→ Embedding ──→ MhaResidual_0 ──→ LnMlp1_0 ──→ Mlp2Residual_0 ──→ ... ──→ VocabProjection
                                  ↑                              ↑
                             mask │                       (skip from MhaResidual)

    Each block: MhaResidual(in + mask) ──→ LnMlp1 ──→ Mlp2Residual(in + skip)

Supports two training modes:
  - Predictive Coding (PC): local Hebbian learning
  - Backpropagation: standard end-to-end gradient training
Both run through fabricpc.training.train; pass a mesh for data parallelism
(see examples/mnist_multi_gpu.py).
Replay prediction and evaluation default to feedforward independently of training.
Multi-task runs reserve the trailing 10% within each corpus block for evaluation.

Usage:
    PYTHONPATH=. python examples/transformer_v2_demo.py
    PYTHONPATH=. python examples/transformer_v2_demo.py --mode backprop --lr 1e-3
    PYTHONPATH=. python examples/transformer_v2_demo.py --mode pc --depth 6 --num_epochs 10
    PYTHONPATH=. python examples/transformer_v2_demo.py --tasks 3 --replay-fraction 0.2 --replay-targets teacher
    PYTHONPATH=. python examples/transformer_v2_demo.py --mode pc --tasks 2 --first-task-mode backprop --replay-prediction feedforward --eval-prediction feedforward


Historical results (before feedforward evaluation became the default;
use --eval-prediction pc for the earlier prediction procedure).
Measured with cuda12, rtx3090, jax 0.10.1; can vary
a few points in perplexity in different jax versions / hardware due to
sensitivity to floating point rounding.
Model parameters: 108,353
Vocab Size: 65
Epoch 1/5 — energy: 2.1198, target_energy: 2.1165
Epoch 2/5 — energy: 1.9861, target_energy: 1.9826
Epoch 3/5 — energy: 2.0056, target_energy: 2.0024
Epoch 4/5 — energy: 1.9770, target_energy: 1.9741
Epoch 5/5 — energy: 1.9691, target_energy: 1.9663
Training completed in 8730.8s
Evaluation completed in 43.7s
Test Accuracy:   33.43%
Test CE Loss:    2.3383
Test Perplexity: 10.36
--- Generating ---
ROMEO: marencan net s ieat aceaimes thall dathak: Tha blag an wince'd ate.
"""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from fabricpc.graph_initialization import initialize_params
from fabricpc.training import evaluate, generate, IterContext, TrainResult, train
from fabricpc.core.inference import InferenceSGDNormClip
from fabricpc.models import create_deep_transformer
from fabricpc.training.replay import (
    HardTargets,
    ReplayContext,
    SelfReplay,
    TeacherTargets,
)
import optax
import time
from fabricpc import setup_jax, __version__

setup_jax()

# Tuned on Tiny Shakespeare, BPE tokenizer (50k-sequence subset, val PPL ~1133).
# NOTE: severe overfitting on this small corpus (train PPL ~85 vs test ~721),
# from two compounding causes: BPE needs a larger corpus than Tiny Shakespeare,
# and the model has no regularization (dropout / weight decay) yet. Placeholder
# default, not a strong config; char-level remains recommended here. See Future
# Work (regularization, larger BPE-suited datasets).
BPE_DEFAULTS = {
    "embed_dim": 128,
    "num_heads": 4,
    "mlp_dim": 512,
    "depth": 4,
    "seq_len": 64,
    "batch_size": 32,
    "num_epochs": 5,
    "infer_steps": 23,
    "lr": 1.676456563307537e-05,
    "eta_infer": 0.06558512264378524,
    "weight_init_std": 0.039890499730518045,
}

# Tuned on Tiny Shakespeare, char tokenizer (two-phase search, val PPL 12.22).
# Phase 1 fixed the architecture; Phase 2 refined lr / eta_infer / infer_steps.
CHAR_DEFAULTS = {
    "embed_dim": 64,
    "num_heads": 8,
    "mlp_dim": 256,
    "depth": 2,
    "seq_len": 128,
    "batch_size": 16,
    "num_epochs": 5,
    "infer_steps": 12,
    "lr": 0.00012108621644524519,
    "eta_infer": 0.0174852165627398,
    "weight_init_std": 0.015166293102182283,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Decomposed PC Transformer on Tiny Shakespeare"
    )
    parser.add_argument(
        "--mode",
        choices=["pc", "backprop"],
        default="pc",
        help="Training mode: predictive coding or backpropagation (default: pc)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=None,
        help="Number of transformer layers (default: tuned per --tokenizer)",
    )
    parser.add_argument(
        "--embed_dim",
        type=int,
        default=None,
        help="Embedding dimension (default: tuned per --tokenizer)",
    )
    parser.add_argument(
        "--num_heads",
        type=int,
        default=None,
        help="Number of attention heads (default: tuned per --tokenizer)",
    )
    parser.add_argument(
        "--mlp_dim",
        type=int,
        default=None,
        help="MLP hidden dimension (default: tuned per --tokenizer)",
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=None,
        help="Sequence length (default: tuned per --tokenizer)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size (default: tuned per --tokenizer)",
    )
    parser.add_argument(
        "--num_epochs",
        type=float,
        default=5,
        help="Number of training epochs (supports fractional)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (default: tuned per --tokenizer)",
    )
    parser.add_argument(
        "--infer_steps",
        type=int,
        default=None,
        help="PC inference steps (default: tuned per --tokenizer)",
    )
    parser.add_argument(
        "--eta_infer",
        type=float,
        default=None,
        help="PC inference learning rate (default: tuned per --tokenizer)",
    )
    parser.add_argument(
        "--weight_init_std",
        type=float,
        default=None,
        help="Weight init std (default: tuned per --tokenizer)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--tokenizer",
        choices=["char", "bpe"],
        default="char",
        help="Tokenizer to use",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print per-batch training energy"
    )
    parser.add_argument(
        "--tasks",
        type=int,
        default=1,
        help="Ordered corpus blocks with within-task holdouts",
    )
    parser.add_argument(
        "--task-test-fraction",
        type=float,
        default=0.1,
        help="Trailing held-out fraction within each task block (multi-task runs)",
    )
    parser.add_argument(
        "--replay-fraction",
        type=float,
        default=0.0,
        help="Replay rows / total batch rows",
    )
    parser.add_argument("--replay-targets", choices=["hard", "teacher"], default="hard")
    parser.add_argument("--replay-windows", type=int, default=128)
    parser.add_argument(
        "--replay-cache", default=None, help="Optional persistent cache directory"
    )
    parser.add_argument(
        "--replay-start-token",
        type=int,
        default=None,
        help="BOS/corpus ID; default cue is newline (char) or the first corpus token (BPE)",
    )
    parser.add_argument(
        "--replay-max-token-fraction",
        type=float,
        default=None,
        help="Optional repetitive-sample filter; disabled by default",
    )
    parser.add_argument(
        "--first-task-mode",
        choices=["pc", "backprop"],
        default=None,
        help="Task-1 learning rule; later tasks use --mode (requires --tasks >= 2)",
    )
    parser.add_argument("--first-task-epochs", type=float, default=None)
    parser.add_argument("--first-task-lr", type=float, default=None)
    parser.add_argument(
        "--replay-prediction",
        choices=["feedforward"],
        default="feedforward",
        help="Frozen-teacher predictions; independent of teacher/student weight learning",
    )
    parser.add_argument(
        "--eval-prediction",
        choices=["pc", "feedforward"],
        default="feedforward",
        help="Evaluation/generation; PC settling is an experimental diagnostic",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Save stage-boundary model parameters (multi-task runs only)",
    )
    parser.add_argument(
        "--load-first-task-checkpoint",
        default=None,
        help="Skip task-1 training and reuse a compatible task-1 model checkpoint",
    )
    parser.add_argument(
        "--stop-after-first-task",
        action="store_true",
        help="Prepare/evaluate only task 1; requires --checkpoint-dir",
    )
    return parser.parse_args(), parser


class _FirstTaskPlan(NamedTuple):
    algorithm: str
    num_epochs: float
    optimizer: object
    learning_rate: float | None = None


def _prediction_algorithm(selection):
    return "backprop" if selection == "feedforward" else "pc"


def _parameter_digest(arrays):
    digest = hashlib.sha256()
    for value in arrays:
        value = np.asarray(value)
        digest.update(str((value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _save_checkpoint(path, params, identity, report):
    """Atomic, pickle-free model snapshot; not an optimizer/sampler resume."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [np.asarray(a) for a in jax.tree_util.tree_leaves(params)]
    metadata = dict(
        format_version=1,
        identity=identity,
        report=report,
        parameter_digest=_parameter_digest(arrays),
    )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, suffix=".npz", delete=False
        ) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(
                stream,
                metadata=json.dumps(metadata, allow_nan=False),
                **{f"p{i:04d}": a for i, a in enumerate(arrays)},
            )
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _load_first_checkpoint(path, template, identity):
    """Reject a different model, vocabulary, dataset partition, seed or content."""
    expected, tree = jax.tree_util.tree_flatten(template)
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        if (
            metadata.get("format_version") != 1
            or metadata.get("report", {}).get("task") != 1
        ):
            raise ValueError("expected a version-1 task-1 model checkpoint")
        if metadata.get("identity") != identity:
            raise ValueError(
                "checkpoint identity mismatch: model, vocabulary, tasks, data or seed differ"
            )
        names = [f"p{i:04d}" for i in range(len(expected))]
        if set(archive.files) != {"metadata", *names}:
            raise ValueError("checkpoint parameter inventory mismatch")
        arrays = [archive[name].copy() for name in names]
    for old, new in zip(expected, arrays):
        if (
            new.shape != old.shape
            or new.dtype != old.dtype
            or not np.all(np.isfinite(new))
        ):
            raise ValueError(
                "checkpoint parameter shape, dtype or finite-value mismatch"
            )
    if _parameter_digest(arrays) != metadata.get("parameter_digest"):
        raise ValueError("checkpoint parameter digest mismatch")
    return (
        jax.tree_util.tree_unflatten(tree, [jnp.asarray(a) for a in arrays]),
        metadata["report"],
    )


class _TokenTaskLoader:
    """Windows within one task segment, using the experiment's fixed token IDs."""

    def __init__(self, data, seq_len, batch_size, seed, shuffle=True):
        self.data = np.asarray(data, dtype=np.int32)
        self.seq_len, self.batch_size = seq_len, batch_size
        self.seed, self.shuffle, self.epoch = seed, shuffle, 0
        self.num_sequences = len(data) - seq_len
        if self.num_sequences < batch_size:
            raise ValueError(
                "each task segment must contain at least one complete batch"
            )

    def __len__(self):
        return self.num_sequences // self.batch_size

    def __iter__(self):
        indices = np.arange(self.num_sequences)
        if self.shuffle:
            np.random.default_rng(self.seed + self.epoch).shuffle(indices)
        self.epoch += 1
        for start in range(0, len(self) * self.batch_size, self.batch_size):
            ids = indices[start : start + self.batch_size]
            yield (
                np.stack([self.data[i : i + self.seq_len] for i in ids]),
                np.stack([self.data[i + 1 : i + self.seq_len + 1] for i in ids]),
            )


def _make_tasks(train_loader, args):
    """Split corpus blocks into disjoint train/test spans before making windows.

    A task is an ordered corpus block, with its own trailing held-out span.
    These proxy tasks do not establish distinct semantic/domain distributions.
    """
    tasks = []
    for i, block in enumerate(np.array_split(train_loader.data, args.tasks)):
        split = len(block) - max(1, int(len(block) * args.task_test_fraction))
        tasks.append(
            (
                _TokenTaskLoader(
                    block[:split], args.seq_len, args.batch_size, args.seed + i
                ),
                _TokenTaskLoader(
                    block[split:], args.seq_len, args.batch_size, args.seed + i, False
                ),
            )
        )
    return tasks


def _train_tasks(
    params,
    structure,
    tasks,
    optimizer,
    config,
    train_key,
    eval_key,
    replay_key,
    replay,
    tokenizer_id,
    start_token,
    algorithm,
    verbose=False,
    *,
    first_task=None,
    evaluation_algorithm=None,
    checkpoint_dir=None,
    checkpoint_identity=None,
    load_first_checkpoint=None,
    stop_after_first_task=False,
):
    """Replay over caller-defined tasks; report actual updated exposure.

    An ordinary start cue adapts the paper's BOS/corpus-token initialization to
    demo corpora without trained BOS markers. Segments test the mechanism, not factual CL.
    """
    if (checkpoint_dir or load_first_checkpoint) and checkpoint_identity is None:
        raise ValueError("checkpoint operations require an explicit identity")
    evaluation_algorithm = evaluation_algorithm or "backprop"
    opt_state = None
    for index, (loader, _) in enumerate(tasks):
        stage_algorithm = (
            first_task.algorithm if index == 0 and first_task else algorithm
        )
        stage_config = (
            {
                **config,
                "num_epochs": first_task.num_epochs,
                "learning_rate": first_task.learning_rate,
            }
            if index == 0 and first_task
            else config
        )
        stage_optimizer = (
            first_task.optimizer if index == 0 and first_task else optimizer
        )
        if index == 1 and first_task is not None:
            opt_state = None
        loaded = None
        if index == 0 and load_first_checkpoint:
            params, loaded = _load_first_checkpoint(
                load_first_checkpoint, params, checkpoint_identity
            )
            if first_task and loaded["algorithm"] != first_task.algorithm:
                raise ValueError(
                    "checkpoint task-1 learning rule differs from --first-task-mode"
                )
            stage_algorithm = loaded["algorithm"]
        before_training = {
            f"task-{index+1}": evaluate(
                params,
                structure,
                tasks[index][1],
                config,
                jax.random.fold_in(jax.random.fold_in(eval_key, index), index),
                algorithm=evaluation_algorithm,
            )
        }
        prepared = None
        if index and replay.fraction:
            prepared = replay.prepare(
                teacher_params=params,
                structure=structure,
                context=ReplayContext(f"task-{index}", tokenizer_id, (start_token,)),
                rng_key=jax.random.fold_in(replay_key, index),
            )
            loader = prepared.mix(loader)
        exposure = {"current_tokens": 0, "replay_tokens": 0}

        def on_step(ctx):
            mask = ctx.batch.get("replay_mask", np.zeros(ctx.batch["x"].shape[0], bool))
            replay_tokens = int(np.asarray(mask).sum()) * ctx.batch["x"].shape[1]
            exposure["replay_tokens"] += replay_tokens
            exposure["current_tokens"] += ctx.batch["x"].size - replay_tokens
            if verbose and (ctx.batch_idx + 1) % 50 == 0:
                print(f"Task {index + 1}, batch {ctx.batch_idx + 1}: {ctx.metrics}")

        if loaded is not None:
            result = TrainResult(params, None, 0, [], [])
        else:
            result = train(
                params,
                structure,
                loader,
                stage_optimizer,
                stage_config,
                jax.random.fold_in(train_key, index),
                algorithm=stage_algorithm,
                opt_state=opt_state,
                verbose=verbose,
                iter_callback=on_step,
            )
        params, opt_state = result.params, result.opt_state
        scores = {
            f"task-{old + 1}": evaluate(
                params,
                structure,
                test,
                config,
                jax.random.fold_in(jax.random.fold_in(eval_key, index), old),
                algorithm=evaluation_algorithm,
            )
            for old, (_, test) in enumerate(tasks[: index + 1])
        }
        report = {
            "task": index + 1,
            "algorithm": stage_algorithm,
            "evaluation_algorithm": evaluation_algorithm,
            "evaluation_protocol": config.get("evaluation_protocol", "caller-defined"),
            "pre_training_evaluation": before_training,
            "task_tokens": {
                "train": len(tasks[index][0].data),
                "test": len(tasks[index][1].data),
            },
            "replay_prediction_algorithm": replay.algorithm,
            "source": "checkpoint" if loaded is not None else "trained",
            "optimizer_reset": index == 1
            and (first_task is not None or load_first_checkpoint is not None),
            "num_epochs": 0 if loaded is not None else stage_config["num_epochs"],
            "learning_rate": (
                loaded.get("learning_rate")
                if loaded is not None
                else stage_config.get("learning_rate")
            ),
            "loaded_checkpoint": (
                str(load_first_checkpoint) if loaded is not None else None
            ),
            "inference": config.get("inference"),
            "replay_fraction": replay.fraction if prepared is not None else 0.0,
            "replay_targets": replay.targets.cache_key,
            "updates": result.step,
            **exposure,
            "replay": dict(prepared.stats) if prepared is not None else {},
            "evaluation": scores,
        }
        if checkpoint_dir:
            checkpoint = Path(checkpoint_dir) / f"task-{index+1:03d}.npz"
            _save_checkpoint(checkpoint, params, checkpoint_identity, report)
            report["checkpoint"] = str(checkpoint)
        print("CL_RESULT " + json.dumps(report, sort_keys=True))
        if index == 0 and stop_after_first_task:
            break
    return result


def main(args=None):
    if args is None:
        args, _ = parse_args()

    use_pc = args.mode == "pc"
    if args.tasks < 1 or (args.replay_fraction and args.tasks == 1):
        raise ValueError("use --tasks >= 2 for replay; --tasks must be positive")
    first_task_requested = any(
        value is not None
        for value in (args.first_task_mode, args.first_task_epochs, args.first_task_lr)
    )
    if args.tasks == 1 and (
        first_task_requested
        or args.checkpoint_dir
        or args.load_first_task_checkpoint
        or args.stop_after_first_task
    ):
        raise ValueError("first-task controls and checkpoints require --tasks >= 2")
    if args.stop_after_first_task and not args.checkpoint_dir:
        raise ValueError("--stop-after-first-task requires --checkpoint-dir")
    for name in ("first_task_epochs", "first_task_lr"):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
    if not np.isfinite(args.task_test_fraction) or not 0 < args.task_test_fraction < 1:
        raise ValueError("task_test_fraction must be finite and in (0, 1)")
    evaluation_algorithm = _prediction_algorithm(args.eval_prediction)
    replay_algorithm = _prediction_algorithm(args.replay_prediction)

    # --- Resolve tuned defaults for any arg left unset (None sentinel) ---
    # An explicit CLI value overrides; otherwise we fill from the tokenizer's
    # tuned constants. Done before batch_size so the tuned batch_size applies.
    use_bpe = args.tokenizer == "bpe"
    defaults = BPE_DEFAULTS if use_bpe else CHAR_DEFAULTS
    for key, val in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, val)

    # --- Batch size ---
    batch_size = args.batch_size
    print(f"{'PC' if use_pc else 'Backprop'} mode: batch_size={batch_size}")
    if (
        first_task_requested
        or args.load_first_task_checkpoint
        or args.replay_prediction
        or args.eval_prediction
    ):
        first_mode = (
            "checkpoint"
            if args.load_first_task_checkpoint
            else (args.first_task_mode or args.mode)
        )
        print(
            f"Training plan: task 1={first_mode}; later tasks={args.mode}; "
            f"teacher prediction={replay_algorithm}; evaluation={evaluation_algorithm}"
        )

    # --- Data ---
    from fabricpc.utils.data import CharDataLoader, BpeDataLoader

    if use_bpe:
        train_loader = BpeDataLoader(
            "train",
            seq_len=args.seq_len,
            batch_size=batch_size,
            shuffle=True,
            seed=args.seed,
        )
        test_loader = BpeDataLoader(
            "test", seq_len=args.seq_len, batch_size=batch_size, shuffle=False
        )
    else:
        train_loader = CharDataLoader(
            "train",
            seq_len=args.seq_len,
            batch_size=batch_size,
            shuffle=True,
            seed=args.seed,
        )
        test_loader = CharDataLoader(
            "test", seq_len=args.seq_len, batch_size=batch_size, shuffle=False
        )

    vocab_size = train_loader.vocab_size
    char_to_ix = train_loader.token_to_idx if use_bpe else train_loader.char_to_idx
    tasks = _make_tasks(train_loader, args) if args.tasks > 1 else None
    if tasks is not None:
        print(
            "Task evaluation: chronological-within-task-v2; "
            "ordered corpus blocks, not a semantic/domain benchmark"
        )
        for index, (task_train, task_test) in enumerate(tasks, 1):
            print(
                f"Task {index}: train_tokens={len(task_train.data)}; "
                f"test_tokens={len(task_test.data)}"
            )

    # --- Model ---
    structure = create_deep_transformer(
        depth=args.depth,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        mlp_dim=args.mlp_dim,
        seq_len=args.seq_len,
        vocab_size=vocab_size,
        inference=InferenceSGDNormClip(
            eta_infer=args.eta_infer,
            infer_steps=args.infer_steps,
            max_norm=5.0,
            latent_decay=0.0,
        ),
        weight_init={"type": "normal", "std": args.weight_init_std},
    )

    # --- Train & Evaluate ---
    master_rng_key = jax.random.PRNGKey(args.seed)
    graph_key, train_key, eval_key = jax.random.split(master_rng_key, 3)

    params = initialize_params(structure, graph_key)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"Model parameters: {n_params:,}")

    train_config = {
        "num_epochs": args.num_epochs,
        "learning_rate": args.lr,
        "evaluation_protocol": "chronological-within-task-v2",
        "inference": {
            "eta_infer": args.eta_infer,
            "infer_steps": args.infer_steps,
            "max_norm": 5.0,
            "latent_decay": 0.0,
        },
    }
    steps_per_epoch = (
        sum(
            len(loader)
            for loader, _ in (
                tasks[1:]
                if first_task_requested or args.load_first_task_checkpoint
                else tasks
            )
        )
        if tasks
        else train_loader.num_sequences // batch_size
    )
    schedule = optax.cosine_decay_schedule(
        init_value=args.lr,
        decay_steps=max(1, round(args.num_epochs * steps_per_epoch)),
        alpha=0.1,
    )
    optimizer = optax.adam(schedule)

    print(f"Vocab Size: {vocab_size}")
    start = time.time()

    def iter_callback(ctx: IterContext):
        if args.verbose and (ctx.batch_idx + 1) % 50 == 0:
            print(
                f"Epoch {ctx.epoch_idx + 1} | Batch {ctx.batch_idx + 1} | "
                f"Energy: {ctx.metrics['energy']:.4f}"
            )

    if tasks is None:
        result = train(
            params,
            structure,
            train_loader,
            optimizer,
            train_config,
            train_key,
            algorithm="pc" if use_pc else "backprop",
            verbose=True,
            iter_callback=iter_callback if args.verbose else None,
        )
    else:
        tokenizer_id = hashlib.sha256(
            json.dumps(char_to_ix, sort_keys=True).encode()
        ).hexdigest()
        checkpoint_identity = {
            "fabricpc_version": __version__,
            "model": {
                key: getattr(args, key)
                for key in (
                    "depth",
                    "embed_dim",
                    "num_heads",
                    "mlp_dim",
                    "seq_len",
                    "weight_init_std",
                )
            },
            "vocab_size": vocab_size,
            "tokenizer": args.tokenizer,
            "vocabulary_hash": tokenizer_id,
            "tasks": args.tasks,
            "seed": args.seed,
            "dataset": "tiny_shakespeare",
            "partition": "chronological-within-task-v2",
            "task_test_fraction": args.task_test_fraction,
            "train_hash": hashlib.sha256(
                np.asarray(train_loader.data).tobytes()
            ).hexdigest(),
            "test_hash": hashlib.sha256(
                np.asarray(test_loader.data).tobytes()
            ).hexdigest(),
        }
        first_task = None
        if first_task_requested:
            first_epochs = (
                args.first_task_epochs
                if args.first_task_epochs is not None
                else args.num_epochs
            )
            first_lr = args.first_task_lr if args.first_task_lr is not None else args.lr
            first_schedule = optax.cosine_decay_schedule(
                init_value=first_lr,
                decay_steps=max(1, round(first_epochs * len(tasks[0][0]))),
                alpha=0.1,
            )
            first_task = _FirstTaskPlan(
                args.first_task_mode or args.mode,
                first_epochs,
                optax.adam(first_schedule),
                first_lr,
            )
        start_token = args.replay_start_token
        if start_token is None:
            start_token = (
                int(train_loader.data[0]) if use_bpe else char_to_ix.get("\n", 0)
            )
        replay = SelfReplay(
            fraction=args.replay_fraction,
            max_windows=args.replay_windows,
            targets=(
                TeacherTargets() if args.replay_targets == "teacher" else HardTargets()
            ),
            cache_dir=args.replay_cache,
            algorithm=replay_algorithm,
            max_token_fraction=args.replay_max_token_fraction,
        )
        result = _train_tasks(
            params,
            structure,
            tasks,
            optimizer,
            train_config,
            train_key,
            eval_key,
            jax.random.fold_in(master_rng_key, 10_000),
            replay,
            tokenizer_id,
            start_token,
            args.mode,
            args.verbose,
            first_task=first_task,
            evaluation_algorithm=evaluation_algorithm,
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_identity=checkpoint_identity,
            load_first_checkpoint=args.load_first_task_checkpoint,
            stop_after_first_task=args.stop_after_first_task,
        )
    trained_params = result.params

    print(f"Training completed in {time.time() - start:.1f}s")

    # --- Evaluate ---
    if tasks is not None:
        print("Final corpus diagnostic: original global test split")
    eval_start = time.time()
    metrics = evaluate(
        trained_params,
        structure,
        test_loader,
        train_config,
        eval_key,
        algorithm=evaluation_algorithm,
    )
    print(f"Evaluation completed in {time.time() - eval_start:.1f}s")

    print(f"Test Accuracy:   {metrics['accuracy'] * 100:.2f}%")
    print(f"Test CE Loss:    {metrics['cross_entropy']:.4f}")
    print(f"Test Perplexity: {metrics['perplexity']:.2f}")

    # --- Text Generation ---
    gen_key = jax.random.PRNGKey(99)
    prompt_text = "ROMEO: "
    if use_bpe:
        seed_indices = train_loader._tok.encode(prompt_text).ids
    else:
        seed_indices = [char_to_ix.get(c, 0) for c in prompt_text]

    current_indices = ([0] * (args.seq_len - len(seed_indices)) + seed_indices)[
        -args.seq_len :
    ]
    prompt = jnp.array(current_indices, dtype=jnp.int32)

    print("--- Generating ---")
    generated = generate(
        trained_params,
        structure,
        prompt,
        max_new_tokens=200,
        rng_key=gen_key,
        temperature=0.8,
        algorithm=evaluation_algorithm,
    )

    # Decode - skip the prompt padding, decode only from where prompt starts
    generated_ids = generated[args.seq_len :]
    print(prompt_text + train_loader.decode(generated_ids))


if __name__ == "__main__":
    main()
