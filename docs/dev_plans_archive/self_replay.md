# Cached self-replay for token models

## Problem and outcome

`examples/transformer_v2_demo.py` trains one token distribution. Add opt-in
sequential tasks and a reusable replay module without changing the transformer
graph or the default demo. The existing
[`build_clamps`](../../fabricpc/training/trainer.py#L208) accepts float soft targets,
[`CrossEntropyEnergy`](../../fabricpc/core/energy.py#L234) scores them, and
[`train`](../../fabricpc/training/trainer.py#L505) accepts any re-iterable sized loader.

The interface is `SelfReplay.prepare(...) -> PreparedReplay`, followed by
`PreparedReplay.mix(loader)`. Preparation owns the independent frozen snapshot,
generation, shifted windows, optional quality filtering, teacher labeling and
cache validation. The loader adapter owns mixing and exposure accounting.

The method reference is [Marek et al., 2026, Sections 2, 4 and Appendix A.1](https://arxiv.org/html/2605.26097v1):
freeze the reference, sample autoregressively at temperature one from a start/corpus
token, and compare sampled-token NTP with forward token-level KL. Fixed-batch
mixing follows the compute-efficient mixed-batch experiment. Persistent caching
and optional filtering are engineering extensions, not a claim of exact reproduction.

## Alternatives

* A `retention=` argument on `train` makes the caller shorter, but couples the
  general trainer to task identities, generation and persistence. Rejected.
* A new stateful `ContinualTrainer` hides transitions and resume, but duplicates
  lifecycle management already present in `train`. Rejected.
* An explicit custom PC loop permits independent replay weights, but duplicates
  inference, normalization and optimizer mechanics. Rejected for this scope.
* A prepared replay loader reuses existing training and isolates the new behavior.
  Chosen. Task transitions remain explicit in the experiment.

No new gate hook is necessary: `optax.chain(optimizer, gate)` is already the
pre-application seam. Its second transformation receives the optimizer's proposed
updates and owns its own state. The existing
[optimizer step](../../fabricpc/training/trainer.py#L452) applies the resulting
update once. This change provides that integration pattern, not a new gate algorithm.

## Interface and invariants

* `ReplayContext` names the transition, tokenizer and a tuple of start/corpus
  token IDs. No stored training examples or demonstration prompts are required.
* `SelfReplay` configures fraction, window budget, target adapter, preparation
  batch size, optional cache directory and optional repetition filtering.
* `HardTargets` retains sampled integer next tokens. `TeacherTargets` uses full
  probability distributions at temperature one. Their shared target interface
  also permits custom target adapters with an explicit stable cache identity.
* Only causal, fixed-length, integer-input token graphs with softmax output,
  cross-entropy energy and one `(length, vocabulary)` target are supported. Causality
  is the caller's contract; V2 attention masks causally by default. Reject incompatible
  shapes, token IDs and nonfinite or unnormalized teacher targets before training.
* Generate at temperature one without top-k/top-p truncation. Retain the start
  token plus generated tokens, then form `x=tokens[:-1]`, `y=tokens[1:]`;
  artificial left-padding and the start token are never targets.
  A private prefix sampler starts at position zero and reads position `t` when
  sampling token `t+1`. Unused future positions are right-padded. The existing
  public sliding-window generator remains unchanged; its left-padding/last-position
  convention would misalign replay with training windows.
* Score each exact replay input window with input-only clamps and read `z_mu`.
  Teacher labels must not be inferred with sampled output targets clamped.
  Compare held-out hard-target CE across arms; soft training energy includes the
  teacher entropy constant and is not the numerical KL itself.
* PC soft targets participate in normal inference and local learning. This does
  not assert equality with a deployment-forward KL gradient or equivalence
  between hard and soft finite-PC inference.
* Copy teacher arrays before preparation. Prepared arrays are host-owned and
  read-only; the teacher can be released when preparation completes.

## Cache and quality

Content-addressed token caches include teacher arrays, graph/inference settings,
tokenizer identity, start token IDs, PC/backprop algorithm, JAX version,
generation/scoring RNG and window/filter budgets. The fraction and target mode
do not affect the token cache. Target caches additionally include
the target adapter's stable identity. Use NumPy archives without pickle, validate
loaded shapes, contents and digests, and publish each file by atomic replacement.

Allocate windows across supplied start tokens, requiring at least one per
identifier. Optional maximum single-token frequency rejects repetitive samples,
with a bounded retry count and an explicit error on an unmet quota. Unfiltered
replay is the default. Report generation/scoring time, rejection counts,
start-token coverage, cache hits, total preparation time and array/storage bytes.
Preparation batch size is part of identity because it may affect generated samples.

## Mixing and budgets

Fraction means replay rows divided by final rows (also prediction positions for
these fixed-length windows). Preserve batch size and loader length. Allocate rows
using cumulative fractional accounting, avoiding permanent rounding at batch 16.
Current rows are sampled from the incoming batch; replacement reduces new-data
exposure under this fixed-update budget. Loader counters describe yielded tokens;
the demo reports exposure from post-update callbacks, since the trainer may pull
an extra loader batch before stopping a fractional epoch.

Convert current targets to one-hot only when mixed with floating replay targets.
Hard-only replay remains integer. Disabled replay returns the original loader;
it performs no teacher snapshot, generation or RNG changes. A fresh adapter starts
its own deterministic mixing stream. Exact mid-task resume is out of scope; cache
reuse and task-transition replay are supported. An independent replay-loss weight
and temperature-scaled student-logit loss are out of scope.

For backprop, a mean mixed loss is `(1-r) L_current + r L_replay`;
up to an overall scale its regularization weight is `lambda=r/(1-r)`.
This is a fraction sweep, not an independent lambda sweep. For finite PC,
soft clamps use the existing inference procedure rather than a separate KL gradient.

## Demo integration and migration inventory

* Add `fabricpc/training/replay.py`, imported explicitly by callers.
* Extend `examples/transformer_v2_demo.py` with opt-in chronological token tasks,
  replay fraction, hard/teacher target selection, cache budget/directory and
  optional repetition filtering. Task chunks are split before forming windows.
  All tasks reuse the original tokenizer and vocabulary. The demo tokenizer has
  no trained BOS markers (BPE reserves a BOS ID without inserting it in data), so
  the default cue is a newline for characters or the first observed corpus token
  for BPE. An explicit start-token option supports models trained with BOS/corpus
  identifiers. Evaluate each seen task after every stage and retain the existing
  final text-generation demonstration.
* With one task and replay disabled, preserve the existing loader, keys, optimizer,
  training call and output path. Existing callers require no migration.
* Add interface tests in `tests/test_replay.py`. The existing trainer/generation
  tests pin the shared path; no shared training mechanics are copied or changed.

Chronological Shakespeare segments demonstrate the mechanism, not semantic/factual
knowledge retention. The repeatable comparison recipe is fractions 0, 0.1, 0.2
and 0.4 crossed with hard/teacher targets, matching splits, initialization, batch
size, update counts and evaluation. Report retention, acquisition, current/replay
exposure and preparation time/storage. Real CL benchmarks and gate-policy
ablations remain experiment work. Hard/soft arms share caches only when they
share the teacher fingerprint; their teachers can diverge in longer sequences.

Example (requires the demo's `tfds` extra):

```bash
PYTHONPATH=. python examples/transformer_v2_demo.py --tasks 3 \
  --replay-fraction 0.2 --replay-targets teacher --replay-windows 128 \
  --replay-cache /tmp/fabricpc-replay
```

Use `--replay-targets hard` for NTP and `--replay-fraction 0` for the sequential
baseline. Each stage emits `CL_RESULT` JSON with all seen task metrics, actual
current/replay token exposure and cache/cost statistics. Keep any existing gate
as the second transformation in `optax.chain(base_optimizer, gate)` in the caller.

## Validation

Check disabled-path identity, shifted labels, free teacher scoring, cache reuse and
invalidation, bounded filtering/coverage, target normalization, fractional mixing
and fixed batch shape. Run real small PC/backprop token models through generation,
preparation and training; verify teacher immutability and soft-target compatibility.
Test an Optax post-optimizer gate, including its state, and run trainer/generation
regressions. Run the repository's Ruff/Black checks and available full test suite.

Completed on CPU with Python 3.13 and JAX 0.12.0.1 using the `dev,experiments`
extras:

* `pytest -q`: **686 passed, 10 skipped** (optional data/visualization extras absent).
  This includes 20 replay tests with real PC/backprop generation and updates.
* `ruff check fabricpc/training/replay.py examples/transformer_v2_demo.py tests/test_replay.py`:
  passed.
* `black --check fabricpc/training/replay.py examples/transformer_v2_demo.py tests/test_replay.py`:
  passed.
* `python examples/transformer_v2_demo.py --help`: passed without TensorFlow.

The full Shakespeare training run and CL ablation matrix have not been run;
the demo integration test uses small synthetic token tasks. The existing
single-task GPU benchmark numbers are not re-measured here.
