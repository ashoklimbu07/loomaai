# Testing

For developers changing loomaai: how to run the tests and the golden-set evaluation, and the latest results.

Last verified: 2026-12-02: tests run on `013b41a6` plus the changes of this branch (see "Latest results")

## Unit tests
The tests use Python's `unittest` (no extra package) and need no MongoDB, Qdrant or network. They live in `tests/`,
which is kept local for now and is not in the repository.

From the Looma-AI folder:
```bash
env/bin/python -m unittest discover -s tests -t .
```
One file only, such as the golden-set evaluation tests:
```bash
env/bin/python -m unittest tests.common.test_rank_metrics tests.common.test_golden_labels \
  tests.common.test_regex_baseline tests.common.test_golden_eval
```
Integration tests under `tests/integration` are skipped unless their settings are given (see each file's docstring).

## Golden-set evaluation
How to run it and read the output: [golden-eval.md](golden-eval.md). Experiment records: [experiments/](experiments/).
Model scorecard: [comparisons/embedding-models.md](comparisons/embedding-models.md).

## Latest results
| Date | Commit | Command | Passed | Failed | Skipped | Notes |
|---|---|---|---|---|---|---|
| 2026-12-02 | `013b41a6` + uncommitted changes: `--kinds` option in `eval_golden.py` | `python -m unittest discover -s tests -t .` | 369 | 0 | 36 | same setup; the 2 new `--kinds` tests failed before the code change |
| 2026-12-02 | `013b41a6` + uncommitted changes: 3 candidate profiles, CLS pooling, evaluation of models without a cutoff | `python -m unittest discover -s tests -t .` | 367 | 0 | 36 | same setup; the CLS-pooling test failed before the code change. Re-embedding the 1,104 e5-small corpus chunks gave a byte-identical `vectors.npy` (sha256 `d0154574…`), so mean pooling is unchanged |
| 2026-12-02 | `013b41a6` + uncommitted changes, after the `ch_id` fix in `regex_baseline.py` | `python -m unittest discover -s tests -t .` | 360 | 0 | 36 | same setup; the added test failed before the fix |
| 2026-12-02 | `013b41a6` + uncommitted changes | `python -m unittest discover -s tests -t .` | 359 | 0 | 36 | `loomaai:latest`, `--network none`, onnxruntime 1.31.1 on `PYTHONPATH`; skips are integration tests without their settings; 65 of the 359 are the new golden-eval tests |
