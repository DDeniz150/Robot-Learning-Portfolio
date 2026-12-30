# Imitation Learning and DAgger
Learn a policy from scripted expert demonstrations with ridge-regression behavior cloning. Evaluate the policy in closed loop from standard and out-of-distribution initial states, then examine iterative dataset aggregation (DAgger), prediction errors and rollout success.

The scripted expert is time based rather than a state-feedback oracle, which is an important limitation of this experimental setup.

## Run
```bash
python imitation_learning.py all
python imitation_learning.py dagger --render
```
Run from this directory. Plots are written to `results/`.

## Reproduced results
The full suite was rerun on Gymnasium 1.3.0 and NumPy 2.4.4. The behavior-cloning run reached a held-out action MSE of 0.0868; the evaluated policy reached the goal in all sampled default-start and out-of-distribution rollouts. DAgger success remained at 100% in those sampled rollouts over six iterations. These figures are specific to the scripted expert and evaluation settings.
