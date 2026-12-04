# weight-transplant

This repo contains code for a blog post: **[Weight Transplants with Platonic Alignment](https://rogerclark.org/post/weight-transplant)**.

We transplanted 4 layers worth of MLP blocks (`L6..L9`) from `Qwen/Qwen2.5-1.5B` (width 1536, 8960 neurons, 152k vocab) directly into `unsloth/Llama-3.2-1B` (width 2048, 8192 neurons, 128k vocab), inspired by [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). The work was performed with Gemini 4 Carbon.

## Results (`L6..L9` = 25% of Llama's MLPs)

| Stage | Training Steps | Held-Out Fact Recall (`68` prompts) |
|---|---:|---:|
| Intact `Llama-3.2-1B` | 0 | 100.0% |
| Sanity check: 4 layers deleted | 0 | 0.0% |
| 1. SVD rotation + variance scale | 0 | 17.6% |
| 2. + Correlation scaling | 0 | 33.8% |
| 3. + Top-256 PCA subspace projection | 0 | 44.1% |
| 4. + Ridge regression alignment | 0 | **51.5%** |
| 5. + Rank-64 adapters (static WikiText, Qwen frozen) | 80 | 73.5% |
| 6. + Rank-64 adapters (on-policy GKD, Qwen frozen) | 80 | **75.0%** |
| Sanity check: trained adapters alone (Qwen zeroed) | 80 | 10.3% |

## Running

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/) (runs on Apple Silicon `mps`):

```bash
uv sync
uv run python run_transplant.py
```

## Files

- `alignment.py` - Procrustes SVD rotation, correlation scaling, PCA subspace projection, ridge regression alignment, and `LowRankMLPAdapter`
- `eval_utils.py` - Character-offset token alignment across differing tokenizers, factual recall evaluation, perplexity, and rollout sampling
- `facts_data.py` - Multi-relation factual benchmark and calibration paragraphs
- `run_transplant.py` - End-to-end experiment runner (writes `results.json`)

## References

- [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) - Vivien Cheng, Jerry Liu, Morris Yau, Chris Ré (2026)
- [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) - Minyoung Huh, Brian Cheung, Tongzhou Wang, Phillip Isola (2024)
- [Displacement Geometry Captures Platonic Shared Reality Across Models and Modalities](https://arxiv.org/abs/2609.24209) - Chenming Shang et al. (2026)
- [Transport and Merge: Cross-Architecture Merging for Large Language Models](https://arxiv.org/abs/2602.05495) - Chenhang Cui et al. (2026)
- [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD)](https://arxiv.org/abs/2306.13649) - Rishabh Agarwal et al. (2024)
- [Self-Distillation Enables Continual Learning (SDFT)](https://self-distillation.github.io/SDFT) - Idan Shenfeld, Mehul Damani, Jonas Hübotter, Pulkit Agrawal (2026)
