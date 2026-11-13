"""Cached self-generated replay for causal, fixed-length token models.

Based on Marek et al., https://arxiv.org/abs/2605.26097: sample a frozen
reference at temperature one from a start/corpus token, and rehearse either
sampled tokens or its full next-token distribution. Persistent caching and the
optional repetition filter are extensions. Soft targets use FabricPC's normal
PC clamps/energy; no equivalence to a deployment-forward KL gradient is assumed.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Protocol
from zipfile import BadZipFile

import jax
import jax.numpy as jnp
import numpy as np

from fabricpc.core.activations import SoftmaxActivation
from fabricpc.core.energy import CrossEntropyEnergy
from fabricpc.core.inference import run_inference
from fabricpc.graph_initialization import initialize_graph_state
from fabricpc.training.trainer import _validate_algorithm, build_clamps, convert_batch


class ReplayTargets(Protocol):
    """Target adapter. Change cache_key whenever labeling behavior changes."""

    cache_key: str
    needs_teacher: bool

    def build(self, hard_targets, teacher_probs):
        """Return integer (N,L) or probability (N,L,V) targets."""
        ...


@dataclass(frozen=True)
class HardTargets:
    """Rehearse the sampled next token (paper's NTP objective)."""

    cache_key = "hard-v1"
    needs_teacher = False

    def build(self, hard_targets, teacher_probs):
        return hard_targets.copy()


@dataclass(frozen=True)
class TeacherTargets:
    """Match teacher probabilities at temperature one using soft CE clamps.

    Soft CE differs from forward KL by fixed teacher entropy. In PC this
    specifies the target energy before settling, rather than appending a loss
    after the local weight update.
    """

    cache_key = "teacher-probs-v1"
    needs_teacher = True

    def build(self, hard_targets, teacher_probs):
        return teacher_probs.copy()


@dataclass(frozen=True)
class ReplayContext:
    """Cache identity and start IDs; no historical example prompts are needed.

    Start IDs should be BOS/corpus tokens recognized by the teacher. For models
    without BOS, an explicitly chosen ordinary start cue is an adaptation.
    """

    transition_id: str
    tokenizer_id: str
    start_token_ids: tuple[int, ...]


def _spec(value):
    """Stable, explicit JSON description of graph/config values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (np.generic, np.ndarray, jax.Array)):
        return _spec(np.asarray(value).tolist())
    if isinstance(value, Mapping):
        return {str(k): _spec(v) for k, v in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [_spec(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return _spec(asdict(value))
    cls = value if isinstance(value, type) else type(value)
    result = {"type": f"{cls.__module__}.{cls.__qualname__}"}
    if hasattr(value, "config"):
        result["config"] = _spec(value.config)
    return result


def _digest(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.asarray(array)
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _read_cache(path, identity, count):
    if path is None or not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            if metadata["count"] != count:
                raise ValueError("cache array count mismatch")
            arrays = [archive[f"array_{i}"].copy() for i in range(count)]
        if metadata["identity"] != identity or metadata["digest"] != _digest(arrays):
            raise ValueError("cache identity or content digest mismatch")
        return arrays
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
        raise ValueError(f"Invalid replay cache {path}: {exc}") from exc


def _write_cache(path, identity, arrays):
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps(
        {"identity": identity, "count": len(arrays), "digest": _digest(arrays)}
    )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, suffix=".npz", delete=False
        ) as f:
            temporary = Path(f.name)
            np.savez_compressed(
                f, metadata=metadata, **{f"array_{i}": a for i, a in enumerate(arrays)}
            )
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_ids(array, shape, vocab, name):
    array = np.asarray(array)
    if array.shape != shape or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be integer tokens with shape {shape}")
    if np.any(array < 0) or np.any(array >= vocab):
        raise ValueError(f"{name} contains token IDs outside the vocabulary")


def _validate_targets(targets, hard_shape, vocab):
    if targets.ndim == 2:
        _validate_ids(targets, hard_shape, vocab, "targets")
    elif (
        targets.shape != (*hard_shape, vocab)
        or not np.issubdtype(targets.dtype, np.floating)
        or not np.all(np.isfinite(targets))
        or np.any(targets < 0)
        or not np.allclose(targets.sum(axis=-1), 1, atol=1e-5, rtol=1e-5)
    ):
        raise ValueError("soft targets must be finite normalized (N,L,V) probabilities")


def _one_hot(tokens, vocab):
    result = np.zeros((*tokens.shape, vocab), dtype=np.float32)
    np.put_along_axis(result, tokens[..., None], 1, axis=-1)
    return result


def _predict(params, structure, inputs, key, algorithm):
    clamps = build_clamps({"x": inputs}, structure, clamp_target=False)
    state = initialize_graph_state(
        structure, inputs.shape[0], key, clamps=clamps, params=params
    )
    if algorithm == "pc":
        state = run_inference(params, state, clamps, structure)
    return state.nodes[structure.task_map["y"]].z_mu


def _generation_kernel(structure, max_new_tokens, algorithm):
    """Compile once per preparation; teacher values remain dynamic inputs."""

    @jax.jit
    def sample(params, prompt, key):
        tokens = jnp.zeros((prompt.shape[0], max_new_tokens + 1), jnp.int32)
        tokens = tokens.at[:, :1].set(prompt)

        def step(carry, index):
            tokens, key = carry
            key, infer_key, sample_key = jax.random.split(key, 3)
            probs = _predict(params, structure, tokens[:, :-1], infer_key, algorithm)
            next_token = jax.random.categorical(sample_key, jnp.log(probs[:, index]))
            return (tokens.at[:, index + 1].set(next_token), key), None

        (tokens, _), _ = jax.lax.scan(step, (tokens, key), jnp.arange(max_new_tokens))
        return tokens

    return sample


def _generate(
    params, structure, prompt, max_new_tokens, rng_key, algorithm, sampler=None
):
    """Sample at each prefix position, matching cached training positions.

    The public sliding-window generator left-pads short prompts and reads the
    last position. Replay instead starts at position zero, with unused future
    positions right-padded; the supplied token model must be causal.
    """

    sampler = sampler or _generation_kernel(structure, max_new_tokens, algorithm)
    return sampler(params, prompt, rng_key)


@dataclass(frozen=True)
class PreparedReplay:
    """Read-only host cache. mix() returns a fresh deterministic loader adapter."""

    x: np.ndarray
    targets: np.ndarray
    vocab_size: int
    fraction: float
    seed: tuple[int, ...]
    stats: Mapping

    def mix(self, loader):
        """Preserve loader length/batch size; replace a fraction of current rows.

        This fixes optimizer steps, not current-data exposure. A new adapter
        starts at epoch zero. Exact mid-task sampler resume is not supported.
        """
        if self.fraction == 0:
            return loader
        return _MixedReplayLoader(self, loader)


class _MixedReplayLoader:
    def __init__(self, replay, loader):
        self.replay, self.loader = replay, loader
        self._epoch = 0
        self._rows = 0
        self.yielded_current_tokens = 0
        self.yielded_replay_tokens = 0

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        replay = self.replay
        rng = np.random.default_rng(np.random.SeedSequence([*replay.seed, self._epoch]))
        self._epoch += 1
        length = replay.x.shape[1]
        for raw in self.loader:
            batch = convert_batch(raw)
            if set(batch) != {"x", "y"}:
                raise ValueError(
                    "replay mixing requires batches containing only x and y"
                )
            x, y = np.asarray(batch["x"]), np.asarray(batch["y"])
            if x.ndim != 2 or not len(x):
                raise ValueError("current inputs must be a nonempty (B,L) batch")
            size = x.shape[0]
            _validate_ids(x, (size, length), replay.vocab_size, "current inputs")
            _validate_targets(y, (size, length), replay.vocab_size)
            count = math.floor((self._rows + size) * replay.fraction) - math.floor(
                self._rows * replay.fraction
            )
            self._rows += size
            current = rng.permutation(size)[: size - count]
            old = rng.integers(len(replay.x), size=count)
            current_y, old_y = y[current], replay.targets[old]
            if current_y.ndim != old_y.ndim:
                if current_y.ndim == 2:
                    current_y = _one_hot(current_y, replay.vocab_size)
                else:
                    old_y = _one_hot(old_y, replay.vocab_size)
            order = rng.permutation(size)
            mask = np.arange(size) >= len(current)
            self.yielded_current_tokens += len(current) * length
            self.yielded_replay_tokens += count * length
            yield {
                "x": np.concatenate([x[current], replay.x[old]])[order],
                "y": np.concatenate([current_y, old_y])[order],
                "replay_mask": mask[order],
            }


@dataclass(frozen=True)
class SelfReplay:
    """Prepare frozen-reference replay once per task transition.

    fraction is replay / total rows, independently of cache size. Hard and soft
    runs reuse token caches when teacher/context/seed match. Quality filtering
    is opt-in and changes the sampled distribution. max_bytes bounds uncompressed
    cache arrays; generation/scoring work is chunked by preparation_batch_size.
    Prediction uses the feedforward ("backprop") path regardless of how teacher
    weights were learned. Full-window PC settling can see suffix information
    absent during prefix generation and is not supported for teacher labeling.
    """

    fraction: float = 0.2
    max_windows: int = 128
    targets: ReplayTargets = HardTargets()
    cache_dir: str | Path | None = None
    algorithm: str = "backprop"
    preparation_batch_size: int = 16
    max_bytes: int = 256 << 20
    max_token_fraction: float | None = None
    deduplicate: bool = False

    def __post_init__(self):
        if self.algorithm != "backprop":
            raise ValueError(
                "replay requires feedforward prediction (algorithm='backprop'); "
                "teacher and student weights may still be trained with PC"
            )
        if not isinstance(self.deduplicate, bool):
            raise ValueError("deduplicate must be boolean")
        if not math.isfinite(self.fraction) or not 0 <= self.fraction < 1:
            raise ValueError("fraction must be finite and in [0, 1)")
        for name in ("max_windows", "preparation_batch_size", "max_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_token_fraction is not None and not 0 < self.max_token_fraction <= 1:
            raise ValueError("max_token_fraction must be in (0, 1]")
        if not isinstance(self.targets.cache_key, str) or not self.targets.cache_key:
            raise ValueError("target adapters need a nonempty stable cache_key")

    def prepare(self, *, teacher_params, structure, context: ReplayContext, rng_key):
        """Freeze, generate, label and cache before any student update.

        Loaded caches are validated and never silently reused for another teacher.
        Disabled replay returns an empty identity adapter without inspecting params.
        """
        if self.fraction == 0:
            return PreparedReplay(
                np.empty((0, 0), np.int32), np.empty((0, 0), np.int32), 0, 0, (), {}
            )
        preparation_start = time.perf_counter()
        _validate_algorithm(self.algorithm, structure)
        if "x" not in structure.task_map or "y" not in structure.task_map:
            raise ValueError("replay requires x and y task mappings")
        inp = structure.nodes[structure.task_map["x"]].node_info
        out = structure.nodes[structure.task_map["y"]].node_info
        if (
            len(inp.shape) != 1
            or len(out.shape) != 2
            or inp.shape[0] != out.shape[0]
            or not isinstance(out.energy, CrossEntropyEnergy)
            or not isinstance(out.activation, SoftmaxActivation)
            or min(out.shape) < 1
        ):
            raise ValueError(
                "replay requires integer (L,) inputs and softmax CE (L,V) output"
            )
        length, vocab = out.shape
        starts = tuple(context.start_token_ids)
        if (
            not isinstance(context.transition_id, str)
            or not context.transition_id
            or not isinstance(context.tokenizer_id, str)
            or not context.tokenizer_id
            or not starts
        ):
            raise ValueError(
                "transition, tokenizer identity and start tokens are required"
            )
        _validate_ids(np.asarray(starts), (len(starts),), vocab, "start tokens")
        if len(set(starts)) != len(starts) or len(starts) > self.max_windows:
            raise ValueError("start tokens must be distinct and fit the window budget")
        estimate = (
            self.max_windows
            * length
            * (4 + (4 * vocab if self.targets.needs_teacher else 4))
        )
        if estimate > self.max_bytes:
            raise ValueError(f"replay needs at least {estimate} bytes, above max_bytes")

        teacher = jax.tree_util.tree_map(jnp.copy, teacher_params)
        seed = tuple(int(x) for x in np.asarray(jax.random.key_data(rng_key)).ravel())
        node_specs = {
            name: {
                "class": _spec(node.node_info.node_class),
                "shape": node.node_info.shape,
                "config": _spec(node.node_info.node_config),
                "activation": _spec(node.node_info.activation),
                "energy": _spec(node.node_info.energy),
                "latent_init": _spec(node.node_info.latent_init),
                "scaling": _spec(node.node_info.scaling_config),
            }
            for name, node in structure.nodes.items()
        }
        description = {
            "version": 2,
            "jax_version": jax.__version__,
            "teacher": _digest(jax.tree_util.tree_leaves(teacher)),
            "nodes": node_specs,
            "edges": _spec(structure.edges),
            "schedule": structure.schedule,
            "task_map": structure.task_map,
            "config": _spec(structure.config),
            "algorithm": self.algorithm,
            "context": _spec(context),
            "seed": seed,
            "windows": self.max_windows,
            "batch_size": self.preparation_batch_size,
            "max_token_fraction": self.max_token_fraction,
            "deduplicate": self.deduplicate,
        }
        identity = hashlib.sha256(
            json.dumps(description, sort_keys=True).encode()
        ).hexdigest()
        directory = Path(self.cache_dir) if self.cache_dir is not None else None
        token_path = directory / f"{identity}.tokens.npz" if directory else None
        loaded = _read_cache(token_path, identity, 5)
        token_hit = loaded is not None
        rejected = 0
        duplicates = 0
        attempts = 0
        generation_start = time.perf_counter()
        if loaded is None:
            windows = []
            seen = set()
            sampler = _generation_kernel(structure, length, self.algorithm)
            for index, start_id in enumerate(starts):
                quota = self.max_windows // len(starts) + (
                    index < self.max_windows % len(starts)
                )
                accepted, attempted = [], 0
                while len(accepted) < quota and attempted < 4 * quota:
                    count = min(self.preparation_batch_size, quota - len(accepted))
                    key = jax.random.fold_in(
                        rng_key, index * (4 * self.max_windows + 1) + attempted
                    )
                    samples = _generate(
                        teacher,
                        structure,
                        jnp.full((count, 1), start_id, jnp.int32),
                        max_new_tokens=length,
                        rng_key=key,
                        algorithm=self.algorithm,
                        sampler=sampler,
                    )
                    samples = np.asarray(jax.block_until_ready(samples), dtype=np.int32)
                    for sample in samples:
                        frequency = (
                            np.bincount(sample[1:], minlength=vocab).max() / length
                        )
                        signature = sample.tobytes()
                        if (
                            self.max_token_fraction is not None
                            and frequency > self.max_token_fraction
                        ):
                            rejected += 1
                        elif self.deduplicate and signature in seen:
                            duplicates += 1
                        else:
                            accepted.append(sample)
                            seen.add(signature)
                    attempted += count
                    attempts += count
                if len(accepted) != quota:
                    raise ValueError(
                        f"quality filter exhausted generation budget for start token {start_id}"
                    )
                windows.extend(accepted)
            windows = np.stack(windows)
            x, hard = windows[:, :-1].copy(), windows[:, 1:].copy()
            loaded = [
                x,
                hard,
                np.asarray(rejected, dtype=np.int64),
                np.asarray(duplicates, dtype=np.int64),
                np.asarray(attempts, dtype=np.int64),
            ]
            _write_cache(token_path, identity, loaded)
        x, hard, stored_rejected, stored_duplicates, stored_attempts = loaded
        shape = (self.max_windows, length)
        _validate_ids(x, shape, vocab, "replay inputs")
        _validate_ids(hard, shape, vocab, "replay targets")
        if not np.array_equal(x[:, 1:], hard[:, :-1]) or not np.all(
            np.isin(x[:, 0], starts)
        ):
            raise ValueError(
                "replay cache has misaligned windows or invalid start identifiers"
            )
        generation_seconds = time.perf_counter() - generation_start

        label_id = hashlib.sha256(
            f"{identity}:{self.targets.cache_key}".encode()
        ).hexdigest()
        target_path = directory / f"{label_id}.targets.npz" if directory else None
        labels = _read_cache(target_path, label_id, 1)
        target_hit = labels is not None
        scoring_start = time.perf_counter()
        if labels is None:
            probs = None
            if self.targets.needs_teacher:

                @jax.jit
                def predict(inputs, key):
                    return _predict(teacher, structure, inputs, key, self.algorithm)

                parts = []
                for offset in range(0, len(x), self.preparation_batch_size):
                    key = jax.random.fold_in(
                        rng_key, 4 * self.max_windows * len(starts) + offset + 1
                    )
                    parts.append(
                        np.asarray(
                            predict(
                                jnp.asarray(
                                    x[offset : offset + self.preparation_batch_size]
                                ),
                                key,
                            ),
                            dtype=np.float32,
                        )
                    )
                probs = np.concatenate(parts)
            targets = np.asarray(self.targets.build(hard, probs))
            _validate_targets(targets, shape, vocab)
            if x.nbytes + targets.nbytes > self.max_bytes:
                raise ValueError("target adapter exceeded max_bytes")
            labels = [targets]
            _write_cache(target_path, label_id, labels)
        targets = labels[0]
        _validate_targets(targets, shape, vocab)
        scoring_seconds = time.perf_counter() - scoring_start
        if x.nbytes + targets.nbytes > self.max_bytes:
            raise ValueError("target adapter exceeded max_bytes")
        x.setflags(write=False)
        targets.setflags(write=False)
        stats = {
            "rejected_duplicates": int(stored_duplicates),
            "generation_attempts": int(stored_attempts),
            "windows": len(x),
            "rejected": int(stored_rejected) + int(stored_duplicates),
            "rejected_repetition": int(stored_rejected),
            "unique_windows": len(np.unique(x, axis=0)),
            "max_observed_token_fraction": float(
                max(np.bincount(s, minlength=vocab).max() / length for s in hard)
            ),
            "generation_seconds": generation_seconds,
            "scoring_seconds": scoring_seconds,
            "preparation_seconds": time.perf_counter() - preparation_start,
            "token_cache_hit": token_hit,
            "target_cache_hit": target_hit,
            "array_bytes": x.nbytes + targets.nbytes,
            "storage_bytes": sum(
                p.stat().st_size for p in (token_path, target_path) if p is not None
            ),
            "start_token_counts": {int(i): int(np.sum(x[:, 0] == i)) for i in starts},
        }
        return PreparedReplay(x, targets, vocab, self.fraction, seed, stats)
