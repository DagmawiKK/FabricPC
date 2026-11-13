"""Gradient-importance retention gate for applied parameter updates.

This is an explicit reference heuristic, not an empirical Fisher/EWC estimator.
Importance uses squared batch gradients from the selected weight-learning rule.
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fabricpc.training.trainer import _batch_grads, convert_batch


class GateStats(NamedTuple):
    steps: jax.Array
    attenuated: jax.Array
    coordinates: jax.Array
    proposed_squared_norm: jax.Array
    applied_squared_norm: jax.Array


def normalize_importance(importance):
    """Normalize each nonzero parameter leaf to mean importance one."""

    def normalize(a):
        mean = jnp.mean(a)
        return jnp.where(mean > 0, a / jnp.maximum(mean, jnp.finfo(a.dtype).tiny), 0)

    return jax.tree_util.tree_map(normalize, importance)


def estimate_importance(params, structure, loader, rng_key, *, algorithm, batches=8):
    """Mean squared batch gradients on current training data, without updates.

    The caller supplies a separate deterministic calibration loader; no held-out
    data or stored previous-task examples are required. Returns normalized
    importance and the actual number of batches used. Calibration cost is extra.
    """
    if isinstance(batches, bool) or not isinstance(batches, int) or batches < 1:
        raise ValueError("importance batches must be a positive integer")
    grads = jax.jit(
        lambda p, b, k: _batch_grads(p, b, structure, k, algorithm=algorithm)[0]
    )
    total = jax.tree_util.tree_map(jnp.zeros_like, params)
    count = 0
    for raw in loader:
        g = grads(params, convert_batch(raw), jax.random.fold_in(rng_key, count))
        total = jax.tree_util.tree_map(lambda a, b: a + jnp.square(b), total, g)
        count += 1
        if count == batches:
            break
    if not count:
        raise ValueError("importance calibration loader is empty")
    total = jax.tree_util.tree_map(lambda a: a / count, total)
    if not all(
        np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves(total)
    ):
        raise ValueError("nonfinite gradient importance")
    return normalize_importance(total), count


def importance_gate(anchor, importance, *, strength=1.0, min_scale=0.05):
    """Gate Adam proposals that increase distance from the previous model.

    Use as ``optax.chain(adam, importance_gate(previous_params, importance))``.
    Toward-anchor proposals pass unchanged; outward proposals are scaled by
    max(min_scale, 1/(1+strength*normalized_importance)). Adam's moments are not
    masked. GateStats reports aggregate attenuation, not prediction guarantees.
    """
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("gate strength must be finite and nonnegative")
    if not math.isfinite(min_scale) or not 0 < min_scale <= 1:
        raise ValueError("gate min_scale must be in (0, 1]")
    if jax.tree_util.tree_structure(anchor) != jax.tree_util.tree_structure(importance):
        raise ValueError("gate anchor and importance must have the same tree")
    for p, q in zip(
        jax.tree_util.tree_leaves(anchor), jax.tree_util.tree_leaves(importance)
    ):
        if (
            p.shape != q.shape
            or not np.isfinite(np.asarray(q)).all()
            or np.any(np.asarray(q) < 0)
        ):
            raise ValueError(
                "gate importance must be finite, nonnegative and match parameters"
            )
    anchor = jax.tree_util.tree_map(jnp.copy, anchor)
    importance = normalize_importance(importance)

    def init(params):
        return GateStats(jnp.array(0), *(jnp.array(0.0) for _ in range(4)))

    def update(updates, state, params=None):
        if params is None:
            raise ValueError("importance gate requires current parameters")

        def scale(p, a, u, q):
            d = p - a
            outward = jnp.square(d + u) > jnp.square(d)
            return jnp.where(outward, jnp.maximum(min_scale, 1 / (1 + strength * q)), 1)

        scales = jax.tree_util.tree_map(scale, params, anchor, updates, importance)
        applied = jax.tree_util.tree_map(lambda u, s: u * s, updates, scales)
        leaves = jax.tree_util.tree_leaves
        attenuated = sum(jnp.sum(s < 1) for s in leaves(scales))
        coordinates = sum(s.size for s in leaves(scales))
        proposed_norm = sum(jnp.sum(jnp.square(u)) for u in leaves(updates))
        applied_norm = sum(jnp.sum(jnp.square(u)) for u in leaves(applied))
        return applied, GateStats(
            state.steps + 1,
            state.attenuated + attenuated,
            state.coordinates + coordinates,
            state.proposed_squared_norm + proposed_norm,
            state.applied_squared_norm + applied_norm,
        )

    return optax.GradientTransformation(init, update)
