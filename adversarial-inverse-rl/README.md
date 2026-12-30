# Adversarial Inverse Reinforcement Learning (AIRL)
Compare a PPO agent trained on the known environment reward against AIRL agents trained on demonstrations from two scripted experts individually and together. The experiments visualize expert returns, learned reward landscapes, policy rollouts, true environment returns and success rates.

## Run
```bash
python airl.py --help
python airl.py --mode all
```
Run from this directory. Existing plots in `results/` are retained from the original experiments. Training depends on the specified Gymnasium, Stable-Baselines3 and imitation versions.
