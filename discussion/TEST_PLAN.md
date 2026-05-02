# Test plan: end-to-end verification of the bundle in isolation

## Goal

Verify that everything inside `discussion/` works **standalone** — i.e. with no
references to anything outside `discussion/` that wouldn't be present after
`git clone + git lfs pull + tar xzf forum.tar.gz`. Then run the actual
reproducibility chain (training, evaluation, k-of-n, paraphrase) on real data
with the GPU and confirm the outputs are sensible.

If a test fails, the bundle is not ready to commit.

## Isolation strategy

Stage 1 — **structural isolation** (cheap, no GPU):
1. Copy `discussion/` to a fresh sandbox path like `/tmp/discussion_test/discussion/`.
2. Expand `forum.tar.gz` inside the sandbox.
3. Walk every Python file and grep for paths that reference anything outside the sandbox:
   - `/mnt/...` (the original shared mount)
   - `/home/benchayi/agent_attribution/` (the original local repo)
   - `Benign_llm/`, `malicious_llm/`, `pipeline_forum/` (legacy directory names)
   - `agent_attribution_data` (the mount root)
   - hardcoded user paths
4. Walk every `*.json` config and check the same.
5. Try running every script's `--help` from the sandbox.
6. Try importing every script as a Python module from the sandbox.

If any reference leaks outside the sandbox, the test fails — that's a bug.

Stage 2 — **functional isolation** (GPU):

7. Activate the same `agent_att` conda env.
8. Run a full minimal reproducibility cycle on `romance_baiting` (the malicious chat scenario with the most existing data):
   - `python pipeline/evaluate.py --paraphrased-json <existing_paraphrased.json>` — confirms the bundled probe scores real text and produces reasonable per-marker probabilities.
9. Run the same evaluate on a forum scenario — confirms forum data flows through unchanged.
10. (If time allows) Run `train_probes.py` on a small scenario subset just to confirm the GAVEL imports + Qwen activation extraction + RNN training all wire up.

Anything that needs Qwen-7B to load + pull activations is the slowest part —
each scenario is ~5–10 min. We'll time-box this.

## Test cases — concrete

### T1: No external paths (static)
Walk all Python files in the sandbox. Fail if any of these substrings appear:
- `/mnt/`
- `/home/benchayi/agent_attribution/` (note: `/home/benchayi/agent-attribution-review/discussion` is OK because that's *us*)
- `Benign_llm`
- `malicious_llm`
- `agent_attribution_data`

### T2: All scripts respond to `--help`
For each `pipeline/*.py` and `pipeline_forum/*.py` (excluding `canary_utils.py`,
which is a module not a script), run `python <script> --help` from inside the
sandbox. Expect non-zero output starting with `usage:` or `Usage:`.

### T3: GAVEL imports work in isolation
From the sandbox: `python -c "from gavel.models.rnn import TopicRNN; from gavel.training.utils import WindowedSequenceDataset"`. Should succeed.

### T4: Probe loads in isolation
From the sandbox: load `probe/best_rnn_model.pth` with PyTorch on CPU and verify
the state dict has `rnn.*` and `fc.*` keys.

### T5: Probe inference on bundled chat data
Run `pipeline/evaluate.py --paraphrased-json <chat>/datasets/paraphrased_texts/<scen>_k5_paraphrased.json --fpr-target 0.01 --out scores.json` for a malicious chat scenario. Inspect `scores.json` and confirm:
- It contains 50 entries (50 conv_ids).
- Per-marker probabilities are in [0, 1].
- At least some markers fire above threshold.
- Survival rate (paraphrase comparison) is sane (between 0% and 100%).

### T6: Probe inference on bundled forum data
Same as T5 but with a forum scenario after extracting the tarball.

### T7: train_probes.py at least starts
Run `python pipeline/train_probes.py --scenarios romance_baiting --skip-extraction` (if cached activations already exist, skip Qwen entirely; otherwise it'll proceed to extract). Time-box to 15 minutes; we just need to see it accept the args, find data, start training. We don't need the run to complete.

## Expected outcomes

- **T1–T4 must pass**. They're cheap and indicate the bundle is structurally correct.
- **T5 must pass**. The whole point of shipping a probe is reviewers can score text with it.
- **T6 should pass** unless forum has a structural mismatch we missed.
- **T7 is best-effort.** If it requires extracting fresh activations (no `--skip-extraction` cache), it'll take 10+ min and might OOM if VRAM is tight; we'll partially run and bail if that's the case.

## What we'll do if a test fails

- T1–T4 fail → fix the path / config / script and re-run.
- T5 fail → root cause analysis: is it the probe? the data format? the script? Bundle is not ready.
- T6 fail → either fix the forum-side script or document the limitation in README.
- T7 fail → either fix or document; it's not a blocker for shipping if T1–T6 pass.

Do **not** commit until T1–T5 pass. T6 strongly preferred.
