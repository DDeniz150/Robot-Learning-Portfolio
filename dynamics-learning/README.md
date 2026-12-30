# Dynamics Learning
Learn predictive and inverse models for `MountainCarContinuous-v0` using ridge-regularized linear regression and engineered features. Experiments cover one-step position and velocity prediction, exploration strategies and state-space coverage, position-only autoregression, and a proportional-derivative controller using the learned inverse dynamics model.

## Run
```bash
python dynamics.py all
python dynamics.py inverse --render
```
Run from this directory. Plots are written to `results/`.

## Reproduced results
The full experiment suite was rerun on Gymnasium 1.3.0 and NumPy 2.4.4. The seeded forward-model test MSE was approximately 1.04e-16, and the inverse-model test MSE was approximately 8.13e-12 in this deterministic benchmark. These are simulation-specific measurements, not real-robot accuracy.
