# MoSDOT: XOR diagnostic

[Paper](https://arxiv.org/abs/2610.10087) · [Project page](https://alex6095.github.io/mosdot/)

Code and samples for the XOR diagnostic of **Fig. 5**: MAC-Flow, MoSDOT without the shared signal
(`mosdot_no_shared`) and MoSDOT with the shared signal (`mosdot`).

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

Run every command below from this folder (`xor/`).

## Fig. 5 from the released samples (CPU)

`samples/` holds 2,000 teacher and student actions of each run in the figure.

```bash
python plot_fig5.py --out outputs/fig5.pdf
```

## From source (GPU)

```bash
python train.py --method macflow
python train.py --method mosdot_no_shared
python train.py --method mosdot
python plot_fig5.py --samples-dir outputs/samples --out outputs/fig5_from_source.pdf
```

Each run trains for 2,000 steps. Every 200 steps it prints the XOR reward of 2,000 teacher and
2,000 student samples (the share of joint actions with opposite signs). GPU training is not
bit-reproducible across devices, JAX versions or runs.

## Layout

```text
train.py        task, training loop and sampling
agents.py       MAC-Flow and MoSDOT agents
sdot.py         SDOT dual solver
networks.py     networks
flax_utils.py   module dictionary and train state
plot_fig5.py    Fig. 5
samples/        released teacher and student samples
```

## Acknowledgements

The XOR task and the MAC-Flow baseline follow [MAC-Flow](https://github.com/DongsuLeeTech/mac-flow),
and the SDOT solver follows [AlignFlow](https://github.com/konglk1203/AlignFlow).
Parts of the code are adapted from [FQL](https://github.com/seohongpark/fql); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

MIT. See [LICENSE](../LICENSE).

To cite this work, see the [repository README](../README.md#citation).
