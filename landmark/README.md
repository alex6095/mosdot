# MoSDOT: landmark experiments

[Paper](https://arxiv.org/abs/2610.10087) · [Project page](https://alex6095.github.io/mosdot/)

Code and checkpoints for the landmark route-locality experiments: the four teachers
(`flow`, `imle`, `drift` and the proposed `mosdot`) and the metrics of **Tables 7 and 8**.

<p align="center">
  <img src="assets/rollouts.gif" width="100%" alt="Landmark policy trajectories of the joint teachers and the factored students of Flow Matching, IMLE, Drift and MoSDOT">
</p>

Landmark policy trajectories (**Fig. 3**): joint teachers (top) and one-step factored students (bottom).

## Setup

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra cuda12     # NVIDIA GPU (CUDA 12)
uv sync                    # CPU only
source .venv/bin/activate
```

With pip (Python 3.10 or newer):

```bash
pip install -r requirements.txt
pip install -U "jax[cuda12]"   # NVIDIA GPU (CUDA 12)
```

Run every command below from this folder (`landmark/`).

## Tables 7 and 8 from the released samples (CPU)

```bash
python metrics/diagnostics/entanglement_deepdive/compute_per_seed_tables.py --out-dir outputs/tables
```

The reference tables are in `metrics/diagnostics/entanglement_deepdive/`.

## MLP-level columns from the released checkpoints (GPU)

`pretrained/mlp/` holds the teacher and the student of every method and seed
(4 methods × 4 seeds) as plain npz files.

```bash
python pipeline/replay_mlp_metrics.py --score-pretrained --aggregate-root outputs/mlp_pretrained
python metrics/diagnostics/entanglement_deepdive/compute_per_seed_tables.py \
    --jacobian-csv outputs/mlp_pretrained/mlp_jacobian_summary.csv \
    --counterfactual-csv outputs/mlp_pretrained/mlp_counterfactual_summary.csv \
    --out-dir outputs/tables_from_pretrained
```

## From source (GPU)

Each run trains for 40,000 steps. `--gpus` takes a comma-separated list, one run per GPU.

```bash
# sample-level inputs: train every method/seed and sample the teachers
python pipeline/run_noise_partition_multiseed.py --gpus 0,1,2,3 --artifact-root outputs/artifacts
# MLP-level inputs: train every method/seed, save and score the networks
python pipeline/replay_mlp_metrics.py --gpus 0,1,2,3 --aggregate-root outputs/mlp_trained
python metrics/diagnostics/entanglement_deepdive/compute_per_seed_tables.py \
    --npz-root outputs/artifacts \
    --jacobian-csv outputs/mlp_trained/mlp_jacobian_summary.csv \
    --counterfactual-csv outputs/mlp_trained/mlp_counterfactual_summary.csv \
    --out-dir outputs/tables_from_source
```

Add `--smoke-steps 20` to the first two commands for a quick run of the whole path.

The `mosdot` teacher reads the SDOT caches in `methods/mosdot/sdot_cache/`. To rebuild one:

```bash
python methods/mosdot/precompute_sdot.py --seed 0 --output outputs/sdot_cache/seed_000.npz
```

GPU training is not bit-reproducible across devices, JAX versions or runs, and `imle` varies
the most between runs. Use the released samples and checkpoints to reproduce the tables.

## Layout

```text
methods/common/   task, networks, agent, training and checkpoints shared by all methods
methods/<name>/   objective and config.json of each teacher
pipeline/         training, sampling and scoring drivers
metrics/          table script, released samples and reference tables
pretrained/mlp/   released networks and SHA256SUMS
assets/           animation of Fig. 3
```

## Acknowledgements

The landmark task and the training setup follow [MAC-Flow](https://github.com/DongsuLeeTech/mac-flow),
and the SDOT solver follows [AlignFlow](https://github.com/konglk1203/AlignFlow).
Parts of the code are adapted from [FQL](https://github.com/seohongpark/fql),
[IMLE Policy](https://github.com/krishanrana/imle_policy) and
[Drifting](https://github.com/lambertae/drifting); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

MIT. See [LICENSE](../LICENSE).

To cite this work, see the [repository README](../README.md#citation).
