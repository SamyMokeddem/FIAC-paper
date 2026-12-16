# Future-Informed Actor-Critic (FIAC)

Code for the paper *Future-Informed Actor-Critic* (Samy Mokeddem, Gaspard Lambrechts, Adrien Bolland,
Damien Ernst), NeurIPS 2026 Workshop on ML×OR.

**Paper:** [arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)

FIAC learns a future-informed critic F(s_t, a_t, z_t) by TD. Here z_t is a feature of the future
truncated trajectory, either exogenous or endogenous. The policy is trained with the future-informed
policy gradient, where F replaces Q.

## Installation

Use Python 3.10:

```bash
python -m venv .venv && source .venv/bin/activate   # or: conda create -n fiac python=3.10
pip install -r requirements.txt
wandb login            # runs log to Weights & Biases; skip it and set WANDB_MODE=disabled to run without
python -m pytest tests/
```

`requirements.txt` pins `torch==2.4.1`, and pip's default wheel bundles CUDA. For a CPU-only build or
another CUDA version, first install torch from <https://pytorch.org/get-started/locally/>, then
install the requirements. Runs use the GPU automatically when one is visible.

## Running

```bash
WANDB_MODE=disabled python main.py --algo FIAC --env_name NoisyFrozenLake-v1 \
    --env_kwargs '{"is_slippery": true, "map_name": "8x8", "noise_std": 0.5}' \
    --future_window_k_state 20 --future_window_k_action 20 --lambda_coef 0.95 \
    --lr 5e-4 --entropy_coef 1e-3 --batch_size 256 --rollout_length 256 --total_timesteps 10000000 --seed 0
```

`python main.py --help` lists every option.

| Paper | `--algo` | Notes |
|---|---|---|
| FIAC, z_t = (s_t, a_t, …, s_{t+K}, a_{t+K}) | `FIAC` | `--future_window_k_{state,action,reward}` set K for each part of z_t; 0 leaves that part out |
| FIAC, z_t = r_T | `FIAC_scalar_z` | z_t is the terminal reward of the rollout's episode |
| FIAC, z_{t>0} = r_T | `FIAC_scalar_masked` | same as above, with z_0 = 0 |
| A2C | `A2C` | the paper's A2C uses `--lambda_coef 1.0` (n-step returns) |
| V-TD-AC | `V_TD_AC` | TD(λ) V critic |
| Q-TD-AC | `Q_TD_AC` | SARSA TD(λ) Q critic |

These are the environments in the paper:

| Paper | `--env_name` | `--env_kwargs` |
|---|---|---|
| UmbrellaChain | `bsuite/UmbrellaChain-v0` | `{"chain_length": 50, "n_distractor": 0}` |
| FrozenLake 8×8 | `FrozenLake-v1` | `{"is_slippery": true, "map_name": "8x8"}` |
| Noisy FrozenLake | `NoisyFrozenLake-v1` | `{"is_slippery": true, "map_name": "8x8", "noise_std": 0.5}` |
| CartPole | `CartPole-v1` | |
| Noisy CartPole | `NoisyCartPole-v1` | `{"noise_std": 2.0}` |

## Reproducing the figures

Each environment has one sweep config in `experiments/runner/configs/`. A config lists every algorithm
on that environment, the hyperparameter ranges we searched, and the seeds. `NoisyFrozenLake-8x8.json`
also holds the z_t ablation of Figure 2. Every list in a config is a swept dimension. The batch runner
launches each combination as a separate `main.py` run:

```bash
MAX_PARALLEL=16 bash experiments/runner/run_batch.sh experiments/runner/configs/NoisyFrozenLake-8x8.json
```

Each run uses one CPU thread, and per-run logs go to `logs/<timestamp>/`. Runs that already finished in
your wandb project are skipped, unless you pass `--force`. Set `WANDB_ENTITY` if your runs are not
under your default wandb entity.

The sweeps are large: from 160 runs (FrozenLake) to 1200 runs (Noisy FrozenLake, Figure 2 ablation included). Each run takes
20M to 100M environment steps.

Once the runs finish, plot each figure:

```bash
python experiments/analysis/run_analysis.py --config experiments/analysis/configs/Figure1-NoisyFrozenLake-8x8.json
python experiments/analysis/run_analysis.py --config experiments/analysis/configs/Figure2-NoisyFrozenLake-8x8-z-ablation.json
```

For each algorithm (in Figure 2, for each feature z_t), the analysis takes the hyperparameter
combination with the best interquartile mean (IQM) over seeds of the area under the smoothed return
curve. It then plots the IQM return curve of that combination with a bootstrap band.
Results go to `experiments/analysis/results/<name>/`. Pass `--project entity/project` to read
runs from a wandb project other than `FIAC`.

## Code layout

```
main.py       entry point: builds env, sampler and agent, runs the training loop, logs to wandb
Envs/         env registration (noisy-reward FrozenLake/CartPole, bsuite UmbrellaChain adapter)
Sampler/      SyncVector: fixed-length rollouts from B parallel envs; window.py: future windows z_t
Models/       actor, V/Q critic and F critic networks
Agents/       actor + critic networks and their optimizers
Algos/        one train(...) loop per algorithm (F_TD_AC*.py are FIAC)
experiments/  runner/ (sweep configs, batch launcher), analysis/ (run selection, plots)
tests/        pytest suite
```

All rollouts are shaped `(B, L, ...)`: B parallel environments × L steps. Environments never reset
inside a rollout. A finished environment is frozen at its last observation with reward 0, and the
losses mask those steps with `(1 - dones)`.

## Citation

```bibtex
@inproceedings{mokeddem2026fiac,
  title     = {Future-Informed Actor-Critic},
  author    = {Mokeddem, Samy and Lambrechts, Gaspard and Bolland, Adrien and Ernst, Damien},
  booktitle = {NeurIPS 2026 Workshop on Mathematical Foundations and Operational Integration of Machine Learning for Uncertainty-Aware Decision-Making (ML$\times$OR)},
  year      = {2026},
  url       = {https://arxiv.org/abs/XXXX.XXXXX}
}
```

## License

MIT, see [LICENSE](LICENSE).
