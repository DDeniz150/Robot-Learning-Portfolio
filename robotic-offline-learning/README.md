# Robotic Imitation and Offline Reinforcement Learning
A prototype workflow for robot manipulation using privileged demonstrations from a KOMO motion planner, a simulated Panda arm, supervised behavior cloning, a replay buffer, and TD3+BC-style offline policy learning. The code includes joint and end-effector action representations, trajectory generation, neural policy training, and simulation-based evaluation.

## Usage
The experiments depend on a working RAI simulation installation and compatible expert demonstration data. The training scripts expect `dataset_eeDelta-200.npy`. The included privileged teacher currently defaults to joint-position control; producing a compatible end-effector dataset needs configuration and validation. No dataset or trained model is bundled. Only load trusted NumPy datasets, as this experimental loader uses pickled objects.

After preparing the expected dataset, select a workflow from this directory:
```bash
python offline_policy.py replay
python offline_policy.py bc
python offline_policy.py td3bc --help
```
The offline training path is a prototype, not a fully validated benchmark. The default TD3+BC alpha is zero in the original configuration; nonzero values are needed to enable the critic term in the actor objective. The current CLI and normalization path should be checked when running new experiments.
