"""Replay's public interface, using real small FabricPC token graphs."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from fabricpc.core.inference import InferenceSGD
from fabricpc.graph_initialization import initialize_graph_state, initialize_params
from fabricpc.models import create_deep_transformer
from fabricpc.training import build_clamps, train
from fabricpc.training import replay as replay_module
from fabricpc.training.replay import (
    HardTargets,
    PreparedReplay,
    ReplayContext,
    SelfReplay,
    TeacherTargets,
)
from conftest import ListLoader, max_param_diff


@pytest.fixture
def token_model(rng_key):
    structure = create_deep_transformer(
        depth=1,
        embed_dim=4,
        num_heads=1,
        mlp_dim=8,
        seq_len=3,
        vocab_size=4,
        inference=InferenceSGD(eta_infer=0.01, infer_steps=2),
    )
    return structure, initialize_params(structure, rng_key)


@pytest.fixture
def context():
    return ReplayContext("task-1", "fixed-vocabulary-v1", (0, 2))


@pytest.fixture
def fake_generation(monkeypatch):
    calls = []

    def generate(params, structure, prompt, max_new_tokens, **kwargs):
        calls.append((params, kwargs))
        continuation = (np.asarray(prompt) + np.arange(1, max_new_tokens + 1)) % 4
        return jnp.asarray(np.concatenate([prompt, continuation], axis=1))

    monkeypatch.setattr(replay_module, "_generate", generate)
    return calls


def test_disabled_replay_has_no_side_effects():
    prepared = SelfReplay(fraction=0).prepare(
        teacher_params=None, structure=None, context=None, rng_key=None
    )
    loader = ListLoader([])
    assert prepared.mix(loader) is loader
    assert not prepared.stats


@pytest.mark.parametrize("fraction", [-0.1, 1, float("nan")])
def test_invalid_fraction(fraction):
    with pytest.raises(ValueError, match="fraction"):
        SelfReplay(fraction=fraction)


def test_cache_shared_by_hard_and_soft_targets(
    token_model, context, rng_key, tmp_path, fake_generation
):
    structure, params = token_model
    replay = SelfReplay(max_windows=4, preparation_batch_size=2, cache_dir=tmp_path)
    hard = replay.prepare(
        teacher_params=params, structure=structure, context=context, rng_key=rng_key
    )
    assert hard.stats["start_token_counts"] == {0: 2, 2: 2}
    np.testing.assert_array_equal(hard.x[:, 1:], hard.targets[:, :-1])
    for old, frozen in zip(
        jax.tree_util.tree_leaves(params),
        jax.tree_util.tree_leaves(fake_generation[0][0]),
    ):
        assert old is not frozen
        np.testing.assert_array_equal(old, frozen)
    count = len(fake_generation)
    soft = replace(replay, targets=TeacherTargets()).prepare(
        teacher_params=params, structure=structure, context=context, rng_key=rng_key
    )
    assert len(fake_generation) == count
    assert soft.stats["token_cache_hit"] and not soft.stats["target_cache_hit"]
    np.testing.assert_array_equal(hard.x, soft.x)
    np.testing.assert_allclose(soft.targets.sum(-1), 1, atol=1e-6)
    assert not soft.x.flags.writeable and not soft.targets.flags.writeable
    again = replace(replay, targets=TeacherTargets(), fraction=0.4).prepare(
        teacher_params=params, structure=structure, context=context, rng_key=rng_key
    )
    assert again.stats["target_cache_hit"] and len(fake_generation) == count


def test_teacher_labels_are_free_predictions(
    token_model, context, rng_key, fake_generation
):
    structure, params = token_model
    replay = SelfReplay(
        max_windows=2,
        preparation_batch_size=2,
        targets=TeacherTargets(),
        algorithm="backprop",
    )
    soft = replay.prepare(
        teacher_params=params, structure=structure, context=context, rng_key=rng_key
    )
    clamps = build_clamps({"x": jnp.asarray(soft.x)}, structure, clamp_target=False)
    state = initialize_graph_state(structure, 2, rng_key, clamps=clamps, params=params)
    np.testing.assert_allclose(soft.targets, state.nodes[structure.task_map["y"]].z_mu)


def test_cache_invalidation_and_corruption(
    token_model, context, rng_key, tmp_path, fake_generation
):
    structure, params = token_model
    replay = SelfReplay(max_windows=2, cache_dir=tmp_path)
    for ctx, model in [
        (context, params),
        (replace(context, tokenizer_id="different"), params),
        (context, jax.tree_util.tree_map(lambda p: p + 0.01, params)),
    ]:
        result = replay.prepare(
            teacher_params=model, structure=structure, context=ctx, rng_key=rng_key
        )
        assert not result.stats["token_cache_hit"]
    first = replay.prepare(
        teacher_params=params, structure=structure, context=context, rng_key=rng_key
    )
    assert first.stats["token_cache_hit"]
    for path in tmp_path.glob("*.tokens.npz"):
        path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Invalid replay cache"):
        replay.prepare(
            teacher_params=params, structure=structure, context=context, rng_key=rng_key
        )


def test_filter_and_memory_budget_are_bounded(
    token_model, context, rng_key, fake_generation
):
    structure, params = token_model
    with pytest.raises(ValueError, match="quality filter exhausted"):
        SelfReplay(max_windows=2, max_token_fraction=0.1).prepare(
            teacher_params=params, structure=structure, context=context, rng_key=rng_key
        )
    assert len(fake_generation) == 4
    with pytest.raises(ValueError, match="max_bytes"):
        SelfReplay(max_windows=2, targets=TeacherTargets(), max_bytes=1).prepare(
            teacher_params=params, structure=structure, context=context, rng_key=rng_key
        )


@pytest.mark.parametrize("fraction", [0.1, 0.2, 0.4])
@pytest.mark.parametrize("soft", [False, True])
def test_mixing_fixed_batch_shape_and_fraction(fraction, soft):
    x = np.zeros((2, 3), np.int32)
    y = np.ones((2, 3), np.int32)
    if soft:
        y = np.broadcast_to(np.array([0.1, 0.7, 0.1, 0.1]), (2, 3, 4))
    prepared = PreparedReplay(x, y, 4, fraction, (0, 42), {})
    batches = ListLoader(
        [(np.full((16, 3), 3, np.int32), np.full((16, 3), 2, np.int32))] * 5
    )
    mixed = prepared.mix(batches)
    results = list(mixed)
    count = sum(batch["replay_mask"].sum() for batch in results)
    assert count == int(80 * fraction)
    assert len(mixed) == len(batches)
    assert mixed.yielded_replay_tokens == count * 3
    for batch in results:
        assert batch["x"].shape == (16, 3)
        old = batch["replay_mask"]
        np.testing.assert_array_equal(batch["x"][old], 0)
        np.testing.assert_array_equal(batch["x"][~old], 3)
        assert batch["y"].shape == ((16, 3, 4) if soft else (16, 3))
        if soft:
            np.testing.assert_allclose(
                batch["y"][old], np.broadcast_to(y[0], batch["y"][old].shape)
            )
            np.testing.assert_array_equal(batch["y"][~old].argmax(-1), 2)


@pytest.mark.parametrize("algorithm", ["pc", "backprop"])
@pytest.mark.parametrize("target_rule", [HardTargets(), TeacherTargets()])
def test_real_replay_training_and_post_optimizer_gate(
    token_model, rng_key, algorithm, target_rule
):
    structure, params = token_model
    before = jax.tree_util.tree_map(np.array, params)
    replay = SelfReplay(max_windows=2, targets=target_rule, fraction=0.5)
    prepared = replay.prepare(
        teacher_params=params,
        structure=structure,
        context=ReplayContext("transition", "tokens", (0,)),
        rng_key=rng_key,
    )
    loader = ListLoader([(np.ones((2, 3), np.int32), np.full((2, 3), 2, np.int32))])
    result = train(
        params,
        structure,
        prepared.mix(loader),
        optax.adam(0.01),
        {"num_epochs": 1},
        rng_key,
        algorithm=algorithm,
        verbose=False,
    )
    assert result.step == 1 and max_param_diff(result.params, params) > 0
    assert max_param_diff(before, params) == 0

    def mask(updates, count, params=None):
        return jax.tree_util.tree_map(jnp.zeros_like, updates), count + 1

    gate = optax.GradientTransformation(lambda p: jnp.array(0), mask)
    gated = train(
        params,
        structure,
        prepared.mix(loader),
        optax.chain(optax.adam(0.01), gate),
        {"num_epochs": 1},
        rng_key,
        algorithm=algorithm,
        verbose=False,
    )
    assert max_param_diff(gated.params, params) == 0
    assert int(gated.opt_state[-1]) == 1


def test_demo_task_report_counts_updates_not_prefetched_batches(
    token_model, rng_key, capsys
):
    spec = importlib.util.spec_from_file_location(
        "transformer_v2_demo",
        Path(__file__).resolve().parents[1] / "examples" / "transformer_v2_demo.py",
    )
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)

    structure, params = token_model
    tasks = [
        (
            demo._TokenTaskLoader(np.arange(20) % 4, 3, 2, i),
            demo._TokenTaskLoader(np.arange(12) % 4, 3, 2, i, False),
        )
        for i in range(2)
    ]
    result = demo._train_tasks(
        params,
        structure,
        tasks,
        optax.adam(0.001),
        {"num_epochs": 0.25},
        rng_key,
        rng_key,
        rng_key,
        SelfReplay(max_windows=2, algorithm="backprop"),
        "tokens",
        0,
        "backprop",
    )
    reports = [
        json.loads(line.removeprefix("CL_RESULT "))
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("CL_RESULT ")
    ]
    assert len(reports) == 2 and len(reports[-1]["evaluation"]) == 2
    assert (
        reports[-1]["current_tokens"] + reports[-1]["replay_tokens"]
        == result.step * 2 * 3
    )


def test_generation_uses_matching_prefix_positions(monkeypatch, rng_key):
    def predict(params, structure, inputs, key, algorithm):
        return jax.nn.one_hot((inputs + 1) % 4, 4)

    monkeypatch.setattr(replay_module, "_predict", predict)
    samples = replay_module._generate(
        None, None, jnp.array([[0], [2]]), 3, rng_key, "backprop"
    )
    np.testing.assert_array_equal(samples, [[0, 1, 2, 3], [2, 3, 0, 1]])


def test_pc_teacher_prediction_is_rejected():
    with pytest.raises(ValueError, match="feedforward prediction"):
        SelfReplay(algorithm="pc")


def test_duplicate_filter_retries_and_counts(token_model, rng_key, monkeypatch):
    structure, params = token_model
    calls = []

    def generate(params, structure, prompt, max_new_tokens, **kwargs):
        calls.append(len(prompt))
        row = [0, 1, 2, 3] if len(calls) == 1 else [0, 2, 3, 0]
        return jnp.asarray([row] * len(prompt))

    monkeypatch.setattr(replay_module, "_generate", generate)
    prepared = SelfReplay(max_windows=2, deduplicate=True).prepare(
        teacher_params=params,
        structure=structure,
        context=ReplayContext("dedup", "vocab", (0,)),
        rng_key=rng_key,
    )
    assert calls == [2, 1]
    assert prepared.stats["rejected_duplicates"] == prepared.stats["rejected"] == 1
    assert prepared.stats["generation_attempts"] == 3
    assert prepared.stats["unique_windows"] == 2


def test_default_teacher_predictions_are_prefix_invariant(token_model, rng_key):
    structure, params = token_model
    inputs = jnp.array([[0, 1, 2], [0, 3, 3]], dtype=jnp.int32)
    replay = SelfReplay()
    probs = replay_module._predict(params, structure, inputs, rng_key, replay.algorithm)
    np.testing.assert_array_equal(probs[0, 0], probs[1, 0])
