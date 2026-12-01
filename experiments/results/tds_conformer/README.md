# TDS + Conformer

| Manifest | Configuration | Implementation |
|---|---|---|
| [`experiment.yaml`](../../tds_conformer/experiment.yaml) | 128-frame chunks | `6aef5b2` |
| [`experiment_256.yaml`](../../tds_conformer/experiment_256.yaml) | 256-frame chunks | `79432b1` |

Both variants use the same [model code](../../tds_conformer/model.py)
and the `single_user` split. The architecture uses future frames within
a chunk and measures offline accuracy.

## Recorded runs

| Chunks | Epochs | Validation CER | Test CER | Evidence |
|---:|---:|---:|---:|---|
| 128 frames | 40 | 27.29% | 28.81% | Local training log; test result shown in the earlier Colab output. |
| 128 frames | 80 | 28.18% | Not verified | Local training log does not contain a test result. |
| 256 frames | 40 | 19.98% | 22.11% | Saved manifest, training results and `selected-test/results.json`. |

The 256-frame run used commit `79432b1c7c539a1fb81e5b801d0d5f9f28b660`,
seed 1501, subject 89335547, batch size 32 and a Tesla T4. The selected
checkpoint is `epoch=39-step=4800.ckpt` (zero-based epoch). The saved
`tds-conformer-chunk256-results.zip` and extracted results folder are in
the local Final project directory; they contain logs, configuration,
checkpoints and separate test results. Store or share the archive outside
Git. The 128-frame 40-epoch training log does not contain the separate test
result, and its complete checkpoint archive has not been verified locally.

The longer 128-frame run used a stretched 80-epoch learning-rate schedule,
so it is not a controlled change to training duration alone. All reported
results are single-seed, single-subject runs; the test session has been
examined across experiments.
