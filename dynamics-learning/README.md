# Dynamics Learning
Learn predictive and inverse models for `MountainCarContinuous-v0` using ridge-regularized linear regression and engineered features. Experiments cover one-step position and velocity prediction, exploration strategies and state-space coverage, position-only autoregression, and a proportional-derivative controller using the learned inverse dynamics model.

## Run
```bash
python dynamics.py all
python dynamics.py inverse --render
```
Run from this directory. Plots are written to `results/`.
