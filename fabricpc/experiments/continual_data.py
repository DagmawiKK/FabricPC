"""Disjoint controlled and corpus-block tasks for the V2 retention study."""

from dataclasses import dataclass
import hashlib

import numpy as np


@dataclass(frozen=True)
class TokenTask:
    name: str
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    seq_len: int
    start_id: int
    answer_index: int = 0

    def identity(self):
        return {
            "name": self.name,
            "seq_len": self.seq_len,
            "start_id": self.start_id,
            "answer_index": self.answer_index,
            "splits": {
                name: {
                    "shape": list(getattr(self, name).shape),
                    "sha256": hashlib.sha256(getattr(self, name).tobytes()).hexdigest(),
                }
                for name in ("train", "validation", "test")
            },
        }


class TaskBatches:
    """Fixed-step random training or bounded stride-context evaluation."""

    def __init__(self, task, split, batch_size, *, seed=0, steps=None, max_eval=512):
        self.task, self.data = task, getattr(task, split)
        self.batch_size, self.seed, self.steps = batch_size, seed, steps
        self.stream = self.data.ndim == 1
        self.count = len(self.data) - task.seq_len if self.stream else len(self.data)
        if self.count < 1 or batch_size < 1 or (steps is not None and steps < 1):
            raise ValueError("task batches require nonempty data and positive budgets")
        stride = task.seq_len if self.stream else 1
        ids = np.arange(0, self.count, stride)
        if len(ids) > max_eval:
            ids = ids[np.linspace(0, len(ids) - 1, max_eval, dtype=int)]
        self.eval_ids = ids

    def __len__(self):
        return (
            self.steps
            if self.steps is not None
            else (len(self.eval_ids) + self.batch_size - 1) // self.batch_size
        )

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for i in range(len(self)):
            ids = (
                rng.integers(self.count, size=self.batch_size)
                if self.steps is not None
                else self.eval_ids[i * self.batch_size : (i + 1) * self.batch_size]
            )
            if self.stream:
                tokens = np.stack(
                    [self.data[j : j + self.task.seq_len + 1] for j in ids]
                )
            else:
                tokens = self.data[ids]
            yield tokens[:, :-1], tokens[:, 1:]


def controlled_tasks(*, digits=3, train_examples=65536, eval_examples=2048, seed=12345):
    """Paper-style arithmetic tasks with disjoint input IDs within each task.

    Tokens: PAD=0, task BOS=1..4, SEP=5, EQ=6, NULL=7, EOS=8, digits=9..18.
    Unary tasks have only 10**digits distinct inputs, so their split sizes are
    capped. Unlike independent random draws, these partitions never share an
    input problem within one task. Generation is implemented locally, not copied
    from or trained through the authors' model framework.
    """
    if not isinstance(digits, int) or not 1 <= digits <= 4:
        raise ValueError("controlled tasks support 1..4 digits")
    if min(train_examples, eval_examples) < 1:
        raise ValueError("dataset sizes must be positive")
    base = 10**digits
    tasks = []
    for index, name in enumerate(("add", "reversal", "sort", "modadd")):
        binary = name in ("add", "modadd")
        total = base**2 if binary else base
        # Avoid allocating a full permutation of a huge binary input space.
        ntrain = min(train_examples, int(0.7 * total))
        neval = min(eval_examples, (total - ntrain) // 2)
        rng = np.random.default_rng(seed + index)
        ids = rng.choice(total, size=ntrain + 2 * neval, replace=False)
        a = ids // base if binary else ids
        b = ids % base if binary else np.zeros_like(ids)
        powers = 10 ** np.arange(digits - 1, -1, -1)
        da = (a[:, None] // powers) % 10
        if name == "add":
            answer = a + b
        elif name == "modadd":
            answer = (a + b) % base
        else:
            transformed = da[:, ::-1] if name == "reversal" else np.sort(da, axis=1)
            answer = transformed @ powers
        answer_start = 2 * digits + 3
        tokens = np.zeros((len(ids), 3 * digits + 5), dtype=np.int32)
        tokens[:, 0] = index + 1
        tokens[:, 1 : digits + 1] = da + 9
        tokens[:, digits + 1] = 5
        tokens[:, digits + 2 : 2 * digits + 2] = (
            (b[:, None] // powers) % 10 + 9 if binary else 7
        )
        tokens[:, 2 * digits + 2] = 6
        answer_powers = 10 ** np.arange(digits, -1, -1)
        tokens[:, answer_start:-1] = (answer[:, None] // answer_powers) % 10 + 9
        tokens[:, -1] = 8
        tasks.append(
            TokenTask(
                name,
                tokens[:ntrain],
                tokens[ntrain : ntrain + neval],
                tokens[ntrain + neval :],
                tokens.shape[1] - 1,
                index + 1,
                answer_start - 1,
            )
        )
    return tasks, 19, "controlled-digits-v1"


def corpus_tasks(tokens, *, seq_len=128, count=4, vocabulary_id="char"):
    """80/10/10 disjoint train/validation/test spans within ordered corpus blocks."""
    tasks = []
    for index, block in enumerate(np.array_split(np.asarray(tokens, np.int32), count)):
        n = len(block)
        a, b = int(0.8 * n), int(0.9 * n)
        if min(a, b - a, n - b) <= seq_len:
            raise ValueError("corpus blocks are too short for disjoint contexts")
        tasks.append(
            TokenTask(
                f"block-{index+1}",
                block[:a],
                block[a:b],
                block[b:],
                seq_len,
                int(block[0]),
            )
        )
    return tasks, vocabulary_id
