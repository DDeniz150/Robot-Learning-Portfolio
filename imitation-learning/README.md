# Imitation Learning and DAgger
Learn a policy from scripted expert demonstrations with ridge-regression behavior cloning. Evaluate the policy in closed loop from standard and out-of-distribution initial states, then examine iterative dataset aggregation (DAgger), prediction errors and rollout success.

The scripted expert is time based rather than a state-feedback oracle, which is an important limitation of this experimental setup.

## Run
```bash
python imitation_learning.py all
python imitation_learning.py dagger --render
```
Run from this directory. Plots are written to `results/`.
