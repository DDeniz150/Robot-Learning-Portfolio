# Robotic Reinforcement Learning
Continuous-control box pushing with a Gymnasium environment backed by RAI and PhysX. The implementation includes physics stepping, observation and reward functions, a scripted pushing policy, SAC/PPO training, and experimental variants for floating manipulation, a Panda arm, joint-space or end-effector control, and randomized starting positions.

## Run
Requires the RAI `robotic` Python package and a working simulation environment (see repository setup).

```bash
python robotic_rl.py --mode train --variant base --runs 1 --steps 100000
python robotic_rl.py --mode train --variant arm_ee --runs 1 --ppo
python robotic_rl.py --mode show --variant base --model models/base_seed_0_final.zip
```

This directory contains the experimental implementation, not validated trained model checkpoints. Full simulator training has not been rerun for this portfolio.
