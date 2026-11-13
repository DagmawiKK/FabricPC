"""Reference gate and controlled-study contracts through real training seams."""

import importlib.util
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import jax
import optax

from fabricpc.experiments.continual_data import controlled_tasks, TaskBatches
from fabricpc.training.retention import importance_gate, estimate_importance
from fabricpc.graph_initialization import initialize_params
from fabricpc.models import create_deep_transformer
from fabricpc.core.inference import InferenceSGD
from fabricpc.training import train
from fabricpc.experiments.continual_data import corpus_tasks
import json


def test_gate_reduces_outward_updates_but_allows_return_and_zero_importance():
    anchor = {"w": jnp.array([0.0, 0.0, 0.0])}
    importance = {"w": jnp.array([1.0, 1.0, 0.0])}
    gate = importance_gate(anchor, importance)
    state = gate.init(anchor)
    proposed = {"w": jnp.array([1.0, -0.5, 1.0])}
    applied, state = gate.update(proposed, state, {"w": jnp.array([1.0, 1.0, 1.0])})
    assert 0 < applied["w"][0] < 1
    assert applied["w"][1] == -0.5 and applied["w"][2] == 1
    assert int(state.steps) == 1 and float(state.attenuated) == 1
    assert float(state.applied_squared_norm) < float(state.proposed_squared_norm)


def test_task_problem_splits_disjoint_and_labels_valid():
    tasks, vocab, _ = controlled_tasks(digits=1, train_examples=20, eval_examples=3)
    assert vocab == 19 and len(tasks) == 4
    for task in tasks:
        sets = [
            set(map(tuple, getattr(task, k)[:, : task.answer_index + 1]))
            for k in ("train", "validation", "test")
        ]
        assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
        assert np.all(task.train[:, 0] == task.start_id) and np.all(
            task.test[:, -1] == 8
        )
        x, y = next(iter(TaskBatches(task, "train", 2, steps=1)))
        np.testing.assert_array_equal(x[:, 1:], y[:, :-1])
        assert x.min() >= 0 and y.max() < vocab
        rows = np.concatenate([task.train, task.validation, task.test])
        a, b = rows[:, 1] - 9, rows[:, 3] - 9
        expected = (
            a + b
            if task.name == "add"
            else ((a + b) % 10 if task.name == "modadd" else a)
        )
        # One digit makes reversal/sorting the identity; arithmetic includes carry.
        actual = 10 * (rows[:, 5] - 9) + rows[:, 6] - 9
        np.testing.assert_array_equal(actual, expected)


def test_calibration_and_gate_use_real_pc_gradients(rng_key):
    task = controlled_tasks(digits=1, train_examples=20, eval_examples=2)[0][0]
    graph = create_deep_transformer(
        depth=1,
        embed_dim=4,
        num_heads=1,
        mlp_dim=8,
        seq_len=task.seq_len,
        vocab_size=19,
        inference=InferenceSGD(eta_infer=0.01, infer_steps=2),
    )
    params = initialize_params(graph, rng_key)
    imp, count = estimate_importance(
        params,
        graph,
        TaskBatches(task, "train", 2, steps=1),
        rng_key,
        algorithm="pc",
        batches=1,
    )
    assert count == 1
    gate = importance_gate(params, imp)
    assert gate is not None


def test_matrix_has_unique_fourteen_conditions():
    spec = importlib.util.spec_from_file_location(
        "retention_study",
        Path(__file__).resolve().parents[1] / "examples/retention_study.py",
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    arms = m.matrix([0, 0.1, 0.2, 0.4])
    assert len(arms) == 14 and len({a[0] for a in arms}) == 14
    assert sum(a[2] == 0 for a in arms) == 2


def test_invalid_gate_parameters():
    with pytest.raises(ValueError):
        importance_gate({"w": jnp.ones(2)}, {"w": jnp.ones(2)}, strength=-1)


def test_zero_importance_does_not_freeze_learning():
    gate = importance_gate({"w": jnp.zeros(3)}, {"w": jnp.zeros(3)})
    updates = {"w": jnp.array([1.0, -2.0, 3.0])}
    applied, _ = gate.update(updates, gate.init(updates), {"w": jnp.zeros(3)})
    np.testing.assert_array_equal(applied["w"], updates["w"])


def test_overshoot_is_outward_and_is_attenuated():
    gate = importance_gate({"w": jnp.zeros(1)}, {"w": jnp.ones(1)})
    u, _ = gate.update({"w": jnp.array([-3.0])}, gate.init(None), {"w": jnp.ones(1)})
    assert abs(float((jnp.ones(1) + u["w"])[0])) < 2


def test_corpus_holdouts_and_prediction_positions_are_disjoint():
    tasks, _ = corpus_tasks(np.arange(1600, dtype=np.int32), seq_len=8)
    for task in tasks:
        assert not set(task.train) & set(task.validation)
        assert not set(task.train) & set(task.test)
        assert not set(task.validation) & set(task.test)
        targets = np.concatenate([y.ravel() for _, y in TaskBatches(task, "test", 2)])
        assert len(np.unique(targets)) == len(targets)


def test_completed_checkpoint_corruption_is_rejected(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "study_audit",
        Path(__file__).resolve().parents[1] / "examples/retention_study.py",
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    (tmp_path / "complete.json").write_text(
        json.dumps({"benchmark": "toy", "stage_count": 1})
    )
    (tmp_path / "stages.json").write_text(
        json.dumps([{"stage": 1, "checkpoint_sha256": "incorrect"}])
    )
    (tmp_path / "stage-01.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        m.verified_complete(tmp_path)


@pytest.mark.parametrize("algorithm", ["pc", "backprop"])
def test_gate_allows_real_learning_and_attenuates_first_adam_step(rng_key, algorithm):
    task = controlled_tasks(digits=1, train_examples=20, eval_examples=2)[0][0]
    structure = create_deep_transformer(
        depth=1,
        embed_dim=4,
        num_heads=1,
        mlp_dim=8,
        seq_len=task.seq_len,
        vocab_size=19,
        inference=InferenceSGD(eta_infer=0.01, infer_steps=2),
    )
    params = initialize_params(structure, rng_key)
    importance = jax.tree_util.tree_map(jnp.ones_like, params)
    optimizer = optax.adam(0.001)
    loader = TaskBatches(task, "train", 2, steps=1)
    plain = train(
        params,
        structure,
        loader,
        optimizer,
        {"num_epochs": 1},
        rng_key,
        algorithm=algorithm,
        verbose=False,
    )
    gated = train(
        params,
        structure,
        loader,
        optax.chain(optimizer, importance_gate(params, importance)),
        {"num_epochs": 1},
        rng_key,
        algorithm=algorithm,
        verbose=False,
    )

    def distance(p):
        return float(
            jnp.sqrt(
                sum(
                    jnp.sum((a - b) ** 2)
                    for a, b in zip(
                        jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(params)
                    )
                )
            )
        )

    assert 0 < distance(gated.params) < distance(plain.params)
    assert distance(gated.params) / distance(plain.params) == pytest.approx(
        0.5, abs=0.001
    )
