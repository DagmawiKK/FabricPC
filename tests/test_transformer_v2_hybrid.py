"""Hybrid BP-teacher/PC-student experiments through the V2 demo runner."""

import importlib.util
import json
from pathlib import Path
import sys
import types

import jax.numpy as jnp
import numpy as np
import optax
import pytest

from conftest import max_param_diff
from fabricpc.core.inference import InferenceSGD
from fabricpc.graph_initialization import initialize_params
from fabricpc.models import create_deep_transformer
from fabricpc.training import TrainResult
from fabricpc.training.replay import SelfReplay, TeacherTargets


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.setattr("fabricpc.setup_jax", lambda: None)
    spec = importlib.util.spec_from_file_location(
        "hybrid_v2_demo",
        Path(__file__).resolve().parents[1] / "examples" / "transformer_v2_demo.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def model(rng_key):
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


def tasks(demo):
    return [
        (
            demo._TokenTaskLoader(np.arange(20) % 4, 3, 2, i),
            demo._TokenTaskLoader(np.arange(12) % 4, 3, 2, i, False),
        )
        for i in range(2)
    ]


def reports(capsys):
    return [
        json.loads(line[10:])
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("CL_RESULT ")
    ]


def test_bp_teacher_pc_student_checkpoint_reuse(
    demo, model, rng_key, tmp_path, monkeypatch, capsys
):
    structure, params = model
    calls = []
    original = demo.train

    def tracked(*args, **kwargs):
        calls.append(
            (kwargs["algorithm"], kwargs["opt_state"] is None, args[4]["num_epochs"])
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(demo, "train", tracked)
    student_optimizer = optax.adam(0.001)
    first = demo._FirstTaskPlan("backprop", 0.5, optax.adam(0.003), 0.003)
    replay = SelfReplay(
        fraction=0.5, max_windows=2, algorithm="backprop", targets=TeacherTargets()
    )
    identity = {"model": "tiny-v2", "seed": 42, "vocabulary": "four-tokens"}
    result = demo._train_tasks(
        params,
        structure,
        tasks(demo),
        student_optimizer,
        {"num_epochs": 0.25},
        rng_key,
        rng_key,
        rng_key,
        replay,
        "tokens",
        0,
        "pc",
        first_task=first,
        evaluation_algorithm="backprop",
        checkpoint_dir=tmp_path / "original",
        checkpoint_identity=identity,
    )
    original_reports = reports(capsys)
    assert calls == [("backprop", True, 0.5), ("pc", True, 0.25)]
    assert original_reports[0]["updates"] == 4
    assert original_reports[1]["updates"] == 2
    assert original_reports[1]["replay_tokens"] == 6
    assert original_reports[1]["optimizer_reset"]
    assert all(
        r["evaluation_algorithm"] == r["replay_prediction_algorithm"] == "backprop"
        for r in original_reports
    )
    assert "energy" not in original_reports[1]["evaluation"]["task-1"]
    assert set(original_reports[1]["pre_training_evaluation"]) == {"task-2"}
    assert original_reports[1]["task_tokens"] == {"train": 20, "test": 12}
    expected_before = demo.evaluate(
        demo._load_first_checkpoint(
            tmp_path / "original" / "task-001.npz", params, identity
        )[0],
        structure,
        tasks(demo)[1][1],
        {"num_epochs": 0.25},
        rng_key,
        algorithm="backprop",
    )
    assert original_reports[1]["pre_training_evaluation"]["task-2"] == expected_before
    assert max_param_diff(result.params, params) > 0

    calls.clear()
    resumed = demo._train_tasks(
        params,
        structure,
        tasks(demo),
        student_optimizer,
        {"num_epochs": 0.25},
        rng_key,
        rng_key,
        rng_key,
        replay,
        "tokens",
        0,
        "pc",
        first_task=first,
        evaluation_algorithm="backprop",
        checkpoint_identity=identity,
        load_first_checkpoint=tmp_path / "original" / "task-001.npz",
    )
    resumed_reports = reports(capsys)
    assert calls == [("pc", True, 0.25)]
    assert resumed_reports[0]["source"] == "checkpoint"
    assert resumed_reports[0]["updates"] == resumed_reports[0]["current_tokens"] == 0
    assert resumed_reports[0]["evaluation"] == original_reports[0]["evaluation"]
    assert (
        resumed_reports[1]["pre_training_evaluation"]
        == original_reports[1]["pre_training_evaluation"]
    )
    assert max_param_diff(result.params, resumed.params) == 0


def test_prepare_only_stops_before_student(demo, model, rng_key, tmp_path, capsys):
    structure, params = model
    result = demo._train_tasks(
        params,
        structure,
        tasks(demo),
        optax.adam(0.001),
        {"num_epochs": 0.25},
        rng_key,
        rng_key,
        rng_key,
        SelfReplay(fraction=0),
        "tokens",
        0,
        "pc",
        first_task=demo._FirstTaskPlan("backprop", 0.25, optax.adam(0.001)),
        evaluation_algorithm="backprop",
        checkpoint_dir=tmp_path,
        checkpoint_identity={"model": "toy"},
        stop_after_first_task=True,
    )
    rows = reports(capsys)
    assert len(rows) == 1 and rows[0]["algorithm"] == "backprop"
    assert (tmp_path / "task-001.npz").exists()
    assert not (tmp_path / "task-002.npz").exists()
    assert result.step == 2


def test_unmodified_task_plan_carries_optimizer_state(
    demo, model, rng_key, monkeypatch, capsys
):
    structure, params = model
    resets = []
    original = demo.train

    def tracked(*args, **kwargs):
        resets.append(kwargs["opt_state"] is None)
        return original(*args, **kwargs)

    monkeypatch.setattr(demo, "train", tracked)
    demo._train_tasks(
        params,
        structure,
        tasks(demo),
        optax.adam(0.001),
        {"num_epochs": 0.25},
        rng_key,
        rng_key,
        rng_key,
        SelfReplay(fraction=0),
        "tokens",
        0,
        "backprop",
    )
    assert resets == [True, False]
    assert all(not r["optimizer_reset"] for r in reports(capsys))


@pytest.mark.parametrize(
    "change,match",
    [
        ("identity", "identity"),
        ("stage", "task-1"),
        ("values", "digest"),
        ("dtype", "dtype"),
    ],
)
def test_checkpoint_rejects_incompatibility_and_corruption(
    demo, model, tmp_path, change, match
):
    _, params = model
    path = tmp_path / "teacher.npz"
    identity = {"model": "tiny-v2", "seed": 42}
    demo._save_checkpoint(path, params, identity, {"task": 1, "algorithm": "backprop"})
    if change == "identity":
        with pytest.raises(ValueError, match=match):
            demo._load_first_checkpoint(path, params, {**identity, "seed": 43})
        return
    with np.load(path, allow_pickle=False) as f:
        arrays = {name: f[name].copy() for name in f.files}
    if change == "stage":
        metadata = json.loads(str(arrays["metadata"]))
        metadata["report"]["task"] = 2
        arrays["metadata"] = json.dumps(metadata)
    elif change == "values":
        arrays["p0000"] = arrays["p0000"] + 0.01
    else:
        arrays["p0000"] = arrays["p0000"].astype(np.float64)
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match=match):
        demo._load_first_checkpoint(path, params, identity)


@pytest.mark.parametrize(
    "flags",
    [
        ["--first-task-mode", "backprop"],
        ["--tasks", "2", "--first-task-lr", "0"],
        ["--tasks", "2", "--first-task-epochs", "nan"],
        ["--tasks", "2", "--stop-after-first-task"],
        ["--tasks", "2", "--task-test-fraction", "0"],
        ["--tasks", "2", "--task-test-fraction", "1"],
        ["--tasks", "2", "--task-test-fraction", "nan"],
    ],
)
def test_invalid_hybrid_flags_fail_before_data_import(demo, monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["demo", *flags])
    args, _ = demo.parse_args()
    with pytest.raises(ValueError):
        demo.main(args)


def test_main_wires_prediction_and_training_modes(demo, monkeypatch, tmp_path, capsys):
    data = types.ModuleType("fabricpc.utils.data")

    class Loader:
        def __init__(self, *args, **kwargs):
            self.data = np.arange(128, dtype=np.int32) % 4
            self.vocab_size = 4
            self.char_to_idx = {"\n": 0, "R": 1, "O": 2, "M": 3}

        def decode(self, ids):
            return "".join("abcd"[int(i)] for i in ids)

    data.CharDataLoader = data.BpeDataLoader = Loader
    monkeypatch.setitem(sys.modules, "fabricpc.utils.data", data)
    seen = {}

    def task_train(*args, **kwargs):
        seen["student"] = args[11]
        seen["teacher_prediction"] = args[8].algorithm
        seen["first"] = kwargs["first_task"]
        seen["evaluation"] = kwargs["evaluation_algorithm"]
        seen["identity"] = kwargs["checkpoint_identity"]
        return TrainResult(args[0], None, 0, [], [])

    def evaluate(*args, **kwargs):
        assert kwargs["algorithm"] == "backprop"
        return {"accuracy": 0.25, "cross_entropy": 1.4, "perplexity": 4.0}

    def generate(params, structure, prompt, max_new_tokens, **kwargs):
        assert kwargs["algorithm"] == "backprop"
        return jnp.concatenate([prompt, jnp.zeros(max_new_tokens, jnp.int32)])

    monkeypatch.setattr(demo, "_train_tasks", task_train)
    monkeypatch.setattr(demo, "evaluate", evaluate)
    monkeypatch.setattr(demo, "generate", generate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "demo",
            "--mode",
            "pc",
            "--tasks",
            "2",
            "--first-task-mode",
            "backprop",
            "--first-task-epochs",
            "2",
            "--first-task-lr",
            "0.002",
            "--depth",
            "1",
            "--embed_dim",
            "4",
            "--num_heads",
            "1",
            "--mlp_dim",
            "8",
            "--seq_len",
            "3",
            "--batch_size",
            "2",
            "--infer_steps",
            "2",
            "--checkpoint-dir",
            str(tmp_path),
        ],
    )
    demo.main()
    assert seen["student"] == "pc"
    assert seen["teacher_prediction"] == seen["evaluation"] == "backprop"
    assert seen["first"].algorithm == "backprop" and seen["first"].num_epochs == 2
    assert seen["first"].learning_rate == 0.002
    assert seen["identity"]["partition"] == "chronological-within-task-v2"
    assert seen["identity"]["task_test_fraction"] == 0.1
    capsys.readouterr()


def test_task_holdouts_belong_to_their_own_blocks(demo):
    args = types.SimpleNamespace(
        tasks=2, seq_len=3, batch_size=2, seed=42, task_test_fraction=0.25
    )
    data = types.SimpleNamespace(data=np.arange(80, dtype=np.int32))
    task_pairs = demo._make_tasks(data, args)
    for i, (train_loader, test_loader) in enumerate(task_pairs):
        block = data.data[i * 40 : (i + 1) * 40]
        np.testing.assert_array_equal(train_loader.data, block[:30])
        np.testing.assert_array_equal(test_loader.data, block[30:])
        train_tokens = set()
        test_tokens = set()
        for loader, tokens in [
            (train_loader, train_tokens),
            (test_loader, test_tokens),
        ]:
            for x, y in loader:
                tokens.update(x.ravel())
                tokens.update(y.ravel())
        assert train_tokens and test_tokens and train_tokens.isdisjoint(test_tokens)


def test_pc_replay_cli_is_rejected_before_loading_data(demo, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["demo", "--replay-prediction", "pc"])
    with pytest.raises(SystemExit):
        demo.parse_args()
