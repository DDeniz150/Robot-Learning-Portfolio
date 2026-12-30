# Robot Learning Portfolio

**Deniz Durmusoglu** - M.Sc. Computer Science, Technische Universit�t Berlin

A selection of my practical academic work in robot learning, reinforcement learning and simulation, with an emphasis on learning dynamics, learning from demonstrations, and continuous-control manipulation. The projects are organized by research problem, with experimental implementations and available results.

## Projects

| Project | Focus | Main tools |
| --- | --- | --- |
| [Robotic reinforcement learning](robotic-reinforcement-learning/) | Simulated box pushing, SAC/PPO, reward design, joint and end-effector control | RAI, PhysX, Gymnasium, Stable-Baselines3 |
| [Robotic imitation & offline RL](robotic-offline-learning/) | Privileged motion-planning teacher, behavior cloning, TD3+BC | RAI, KOMO, PyTorch |
| [Imitation learning & DAgger](imitation-learning/) | Expert trajectories, behavior cloning, dataset aggregation, generalization | NumPy, Gymnasium |
| [Adversarial inverse RL](adversarial-inverse-rl/) | Reward learning from demonstrations, PPO comparison | PyTorch, imitation, Stable-Baselines3 |
| [Dynamics learning](dynamics-learning/) | Forward and inverse dynamics, exploration, autoregression, PD control | NumPy, Gymnasium |

## Selected experimental results

| AIRL | DAgger | Dynamics learning |
| --- | --- | --- |
| ![AIRL success rate](adversarial-inverse-rl/results/airl_comparison_success_rate.png) | ![DAgger success rate](imitation-learning/results/dagger_success_rate.png) | ![Exploration MSE](dynamics-learning/results/exploration_mse_comparison.png) |

The MountainCar directories contain experimental figures. The robotic manipulation directories contain simulation and learning implementations; trained checkpoints and validated demonstration datasets are not included.

## Setup

Install the MountainCar dependencies in a Python 3.11 virtual environment:

```bash
python -m venv .venv
# Activate the virtual environment appropriate to your operating system
python -m pip install -r requirements.txt
```

For robot manipulation experiments, additionally install the [RAI robotic package](https://github.com/MarcToussaint/robotic/) with simulator support appropriate to your platform. Consult the individual project READMEs for working directories, run commands, and limitations.

## Source and scope

These implementations and experiments were developed during my Robot Learning studies at TU Berlin. Some simulation environments, scripted policies and learning utilities build on course-provided code and existing research implementations; their source references and applicable notices are retained. The portfolio highlights my work and experimental experience without claiming sole authorship of the underlying frameworks or algorithms. See [source notes](SOURCES.md).

