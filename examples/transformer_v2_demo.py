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

Usage:
    PYTHONPATH=. python examples/transformer_v2_demo.py
    PYTHONPATH=. python examples/transformer_v2_demo.py --mode backprop --lr 1e-3
    PYTHONPATH=. python examples/transformer_v2_demo.py --mode pc --depth 6 --num_epochs 10
    PYTHONPATH=. python examples/transformer_v2_demo.py --tasks 3 --replay-fraction 0.2 --replay-targets teacher


Results (default call, cuda12, rtx3090, jax 0.10.1, can vary
a few points in perplexity in different jax versions / hardware due to
sensitivity to floating point rounding).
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
import jax
import jax.numpy as jnp
import numpy as np
from fabricpc.graph_initialization import initialize_params
from fabricpc.training import evaluate, generate, IterContext, train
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
from fabricpc import setup_jax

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
        "--tasks", type=int, default=1, help="Chronological token tasks"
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
    return parser.parse_args(), parser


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


def _make_tasks(train_loader, test_loader, args):
    """Partition tokens before windows, avoiding overlap across task segments."""
    return [
        (
            _TokenTaskLoader(a, args.seq_len, args.batch_size, args.seed + i),
            _TokenTaskLoader(b, args.seq_len, args.batch_size, args.seed + i, False),
        )
        for i, (a, b) in enumerate(
            zip(
                np.array_split(train_loader.data, args.tasks),
                np.array_split(test_loader.data, args.tasks),
            )
        )
    ]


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
):
    """Paper-based replay over chronological segments; report actual updated exposure.

    An ordinary start cue adapts the paper's BOS/corpus-token initialization to
    demo corpora without trained BOS markers. Segments test the mechanism, not factual CL.
    """
    opt_state = None
    for index, (loader, _) in enumerate(tasks):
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

        result = train(
            params,
            structure,
            loader,
            optimizer,
            config,
            jax.random.fold_in(train_key, index),
            algorithm=algorithm,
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
                algorithm=algorithm,
            )
            for old, (_, test) in enumerate(tasks[: index + 1])
        }
        print(
            "CL_RESULT "
            + json.dumps(
                {
                    "task": index + 1,
                    "algorithm": algorithm,
                    "replay_fraction": replay.fraction if prepared is not None else 0.0,
                    "replay_targets": replay.targets.cache_key,
                    "updates": result.step,
                    **exposure,
                    "replay": dict(prepared.stats) if prepared is not None else {},
                    "evaluation": scores,
                },
                sort_keys=True,
            )
        )
    return result


def main(args=None):
    if args is None:
        args, _ = parse_args()

    use_pc = args.mode == "pc"
    if args.tasks < 1 or (args.replay_fraction and args.tasks == 1):
        raise ValueError("use --tasks >= 2 for replay; --tasks must be positive")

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
    tasks = _make_tasks(train_loader, test_loader, args) if args.tasks > 1 else None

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

    train_config = {"num_epochs": args.num_epochs}
    steps_per_epoch = (
        sum(len(loader) for loader, _ in tasks)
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
            algorithm=args.mode,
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
        )
    trained_params = result.params

    print(f"Training completed in {time.time() - start:.1f}s")

    # --- Evaluate ---
    eval_start = time.time()
    metrics = evaluate(
        trained_params,
        structure,
        test_loader,
        train_config,
        eval_key,
        algorithm="pc" if use_pc else "backprop",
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
        algorithm="pc" if use_pc else "backprop",
    )

    # Decode - skip the prompt padding, decode only from where prompt starts
    generated_ids = generated[args.seq_len :]
    print(prompt_text + train_loader.decode(generated_ids))


if __name__ == "__main__":
    main()
