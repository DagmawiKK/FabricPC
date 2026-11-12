# Cached self-replay for token models

## Review corrections

Replay and primary evaluation use feedforward predictions independently of the
weight-learning algorithm. A causal attention mask does not ensure prefix
invariance after global PC settling: inference gradients and sequence-wide norm
clipping can couple earlier positions to later inputs. The replay module now
rejects `algorithm="pc"` rather than labeling a generated prefix with a
different, completed-window context. Teachers may still be trained with PC.
The demo defaults both prediction controls to feedforward; explicit PC evaluation
remains an experimental diagnostic, not the primary autoregressive metric.

An alternative is to cache the precise PC distribution used at every sampling
step and evaluate with that same padded-prefix procedure. This defines a valid
autoregressive sampling procedure without requiring suffix-invariant full-window
PC inference, but it adds target-cache/provenance and prefix-evaluation work.
Deferred in favor of feedforward teachers. Merely changing defaults while keeping
the mismatched PC replay path available was rejected as leaving a correctness bug.
No changes to PC learning, inference solvers, or transformer nodes are needed.

For multi-task runs, split the training corpus into ordered task blocks, then
reserve a configurable trailing fraction of each block as that task's test data
before forming windows. The existing global test stream remains a separate final
corpus diagnostic. This replaces independent train/test chunk pairing; the
checkpoint partition identity changes to `chronological-within-task-v2`, including
the held-out fraction, so earlier checkpoints are rejected rather than silently
evaluated under new splits. Report task train/test token counts. These are corpus
block tasks with within-block holdouts, not a semantic/domain CL benchmark.
Measure the current task before each training stage, in addition to evaluating
all seen tasks afterward, so acquisition can be assessed against its starting
performance. Reused checkpoint stages do not represent new training.

Hard replay and teacher-target replay remain alternative supervision choices.
A hard/soft mixture is optional, not a missing distillation objective. Soft CE
differs from forward KL by teacher entropy mathematically, but the implemented
probability floor changes the ordinary unclipped objective where active; finite
PC updates also do not establish deployment-forward KL gradient equivalence.

Migration: update SelfReplay defaults/validation, the demo's prediction controls,
task splitting, checkpoint identity, and stage reports; migrate all replay tests
to keep teacher prediction independent of student training. Tests must verify
suffix-invariant feedforward labels, rejection of PC replay, disjoint within-task
windows, pre-training metrics, and unchanged BP-teacher/PC-student reuse.
No retention-gate policy exists in this repository. Post-Adam gate integration is
tested, but the requested gate conditions and ratio sweep remain experiment work;
neither a hard/soft mixture nor a placeholder gate completes that matrix.

Review-correction validation (Python 3.13.15, JAX 0.12.0.1, CPU):

* `python -B -m pytest -q -p no:cacheprovider tests/test_replay.py tests/test_transformer_v2_hybrid.py`:
  **39 passed**.
* `python -B -m pytest -q -p no:cacheprovider`: **705 passed, 10 skipped**;
  optional data/visualization extras absent. The two warnings concern Optuna's
  experimental sampler configuration and the existing late demo `setup_jax` call.
* `black --check` and `ruff check` on the demo, replay module, and both replay
  test files passed. `git diff --check` and the demo's `--help` also passed.

An additional CPU smoke experiment exercised the revised demo's `main()` with
8,192 cached Shakespeare characters, a BP teacher, and three PC student arms.
Only dataset loading used an in-memory adapter; TensorFlow I/O was not exercised.
Each student completed 229 updates. Cache reuse reproduced the final student
parameters bitwise. This checks execution and reproducibility, not a robust
retention benefit; no full GPU experiment under the revised protocol was run locally.

## Hybrid teacher/student extension

The V2 demo additionally needs independent first-task training, replay prediction,
and evaluation controls for a BP-trained teacher followed by a PC student. Keep
the graph, node equations, and core trainer unchanged. Expose `--first-task-mode`,
`--first-task-epochs`, `--first-task-lr`, `--replay-prediction`, and
`--eval-prediction`. Prediction controls now default to feedforward independently
of the training mode; unspecified first-task controls retain the original behavior.

The first-task plan owns its optimizer/schedule; initialize fresh student optimizer
state after that plan. Feedforward prediction uses the trainer's `backprop`
prediction path without performing any weight updates. Later student updates
still use `--mode pc`. This isolates the unconstrained CE-output relaxation concern
in free PC inference; it is not a change to PC weight learning.

Save optional, atomic model checkpoints through `--checkpoint-dir`. These are
stage-boundary parameter snapshots, not mid-task optimizer/sampler resumes.
`--stop-after-first-task` prepares a teacher without training later tasks and
requires a checkpoint directory.
`--load-first-task-checkpoint` reuses a completed task-1 snapshot so baseline,
hard, and teacher arms start from identical weights without retraining the teacher.
Validate format, parameter shapes/dtypes, architecture/scaling, vocabulary,
task partition/data digests, and seed before loading. Reject incompatible files.
Log checkpoint reuse explicitly with zero task-1 updates/exposure and record the
actual training, replay-prediction, and evaluation algorithms per stage. Keep the
same first-task initialization, fresh student optimizer, and evaluation across arms.

A separate continual-trainer abstraction or changes to transformer nodes would add
unnecessary coupling; these are experiment-runner choices. Migrate the demo's one
multi-task call and its integration tests. Verify real BP-to-PC updates, optimizer
reset, feedforward teacher targets/evaluation, checkpoint round-trip equivalence,
and rejection of incompatible checkpoints. This extension still uses chronological
Shakespeare chunks and does not add the paper's four-task dataset benchmark.

Example, from the repository root (run in the same shell):

```bash
experiment_dir="results/hybrid-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$experiment_dir"
set -o pipefail

CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda python -u examples/transformer_v2_demo.py \
  --mode pc --tasks 2 --tokenizer char --seed 42 \
  --first-task-mode backprop --first-task-epochs 3 --first-task-lr 0.0003 \
  --num_epochs 1 --lr 0.00012108621644524519 \
  --replay-prediction feedforward --eval-prediction feedforward \
  --stop-after-first-task --checkpoint-dir "$experiment_dir/teacher" \
  --verbose 2>&1 | tee "$experiment_dir/teacher_prepare.log"

# Inspect the task-1 held-out metrics before comparing student conditions.
for condition in baseline hard teacher; do
  fraction=0.2
  targets=hard
  if [ "$condition" = baseline ]; then fraction=0; fi
  if [ "$condition" = teacher ]; then targets=teacher; fi
  if ! CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda python -u examples/transformer_v2_demo.py \
    --mode pc --tasks 2 --tokenizer char --seed 42 \
    --first-task-mode backprop --num_epochs 1 --lr 0.00012108621644524519 \
    --load-first-task-checkpoint "$experiment_dir/teacher/task-001.npz" \
    --replay-prediction feedforward --eval-prediction feedforward \
    --replay-fraction "$fraction" --replay-targets "$targets" --replay-windows 128 \
    --replay-cache "$experiment_dir/$condition/cache" \
    --checkpoint-dir "$experiment_dir/$condition/checkpoints" \
    --verbose 2>&1 | tee "$experiment_dir/$condition.log"; then
    break
  fi
done
```

The teacher budget/rate above is a starting configuration, not a measured claim
of teacher quality. Check the task-1 validation results. `CL_RESULT` logs use the
internal algorithm name `backprop` for feedforward evaluation and teacher
prediction; only the actual training `algorithm` field indicates weight learning.
On loading task 1, `source=checkpoint` and update/exposure counts are zero. Task 2
uses `algorithm=pc` and freshly initialized student Adam state. No raw-logit loss,
temperature sweep, gate policy, or new dataset is introduced by this extension.

Original extension validation, before review corrections (Python 3.13,
JAX 0.12.0.1, CPU):

* `python -m pytest -q tests/test_transformer_v2_hybrid.py tests/test_replay.py`:
  **32 passed**. Real BP-to-PC training and checkpoint reload produced identical
  final student parameters. Tests also verify fresh optimizer state, teacher-only
  preparation, main-entry-point mode selection, early argument rejection, and
  checkpoint identity/content/dtype checks.
* `python -m pytest -q`: **698 passed, 10 skipped** with the installed contributor
  dependencies and optional TensorFlow/visualization dependencies absent.
* Ruff, Black, `git diff --check`, and the demo's `--help` passed.

Those checks did not include full Shakespeare training. Subsequent server runs
used the old independent evaluation slices; their measurements remain historical
diagnostics and cannot establish within-task retention under the revised splits.
The revised protocol needs fresh server experiments.

## Problem and outcome

`examples/transformer_v2_demo.py` trains one token distribution. Add opt-in
sequential tasks and a reusable replay module without changing the transformer
graph. Feedforward prediction is now the demo default independently of learning.
The existing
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
* Only causal feedforward, fixed-length, integer-input token graphs with softmax output,
  cross-entropy energy and one `(length, vocabulary)` target are supported. Causality
  is the caller's contract; V2 attention masks causally by default. PC settling
  is not a supported teacher prediction procedure. Reject incompatible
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
  teacher entropy constant and is not the numerical KL itself. The energy's
  probability floor also modifies ordinary unclipped CE/KL where active.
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
  optional repetition filtering. Task blocks each have their own trailing holdout,
  selected before forming windows; the original global test is reported separately.
  All tasks reuse the original tokenizer and vocabulary. The demo tokenizer has
  no trained BOS markers (BPE reserves a BOS ID without inserting it in data), so
  the default cue is a newline for characters or the first observed corpus token
  for BPE. An explicit start-token option supports models trained with BOS/corpus
  identifiers. Evaluate each seen task after every stage and retain the existing
  final text-generation demonstration.
* With one task and replay disabled, preserve the existing loader, keys, optimizer,
  and training call. Prediction defaults to feedforward; explicit PC evaluation
  remains available as a diagnostic.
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

Check disabled-path identity, shifted labels, feedforward teacher scoring, cache reuse and
invalidation, bounded filtering/coverage, target normalization, fractional mixing
and fixed batch shape. Run real small token models through feedforward generation,
preparation and PC/backprop training; verify teacher immutability and soft targets.
Test an Optax post-optimizer gate, including its state, and run trainer/generation
regressions. Run the repository's Ruff/Black checks and available full test suite.

Original implementation validation, before hybrid/review corrections, on CPU with
Python 3.13 and JAX 0.12.0.1 using the `dev,experiments` extras:

* `pytest -q`: **686 passed, 10 skipped** (optional data/visualization extras absent).
  This includes 20 replay tests with real PC/backprop generation and updates.
* `ruff check fabricpc/training/replay.py examples/transformer_v2_demo.py tests/test_replay.py`:
  passed.
* `black --check fabricpc/training/replay.py examples/transformer_v2_demo.py tests/test_replay.py`:
  passed.
* `python examples/transformer_v2_demo.py --help`: passed without TensorFlow.

Those checks did not include full Shakespeare training or the CL ablation matrix;
the demo integration test uses small synthetic token tasks. The original
single-task GPU numbers use the earlier PC prediction procedure; the module
docstring now labels them historical because evaluation defaults changed.
