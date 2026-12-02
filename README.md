**NeurIPS 2026**

# MoSDOT: Multi-Agent Coordination via Support-Preserving Distillation

[Paper](https://arxiv.org/abs/2610.10087) | [Project Page](https://alex6095.github.io/mosdot/) | [Video](https://alex6095.github.io/mosdot/#video) | [Code](landmark/)

![MoSDOT overview](https://alex6095.github.io/mosdot/assets/figures/teaser.gif)

## Overview

Better coordination starts with a better teacher: align source noise with joint-action modes, then distill into local one-step policies. MoSDOT uses semi-discrete optimal transport for cleaner teachers and support-preserving decentralized distillation.

## Code

[`landmark/`](landmark/) holds the code, samples and checkpoints of the landmark experiments
(Tables 7 and 8). See its README for setup and commands.

## Citation

```bibtex
@inproceedings{lee2026mosdot,
  title = {Multi-Agent Coordination via Support-Preserving Distillation},
  author = {Sangmin Lee and Youngju Na and Chanmi Lee and Sung-eui Yoon},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
