import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch as th

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

from imitation.algorithms.adversarial.airl import AIRL
from imitation.data import types
from imitation.rewards.reward_nets import BasicShapedRewardNet
from imitation.util.networks import RunningNorm
from imitation.util.util import make_vec_env


ENV_ID = "MountainCarContinuous-v0"
OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)


# ============================================================
# Scripted expert policies
# ============================================================

def expert1(t):
    if t < 50:
        return np.array([-1.0], dtype=np.float32)
    elif t < 100:
        return np.array([1.0], dtype=np.float32)
    return np.array([0.0], dtype=np.float32)


def expert2(t):
    if t < 50:
        return np.array([1.0], dtype=np.float32)
    elif t < 100:
        return np.array([0.0], dtype=np.float32)
    elif t < 150:
        return np.array([1.0], dtype=np.float32)
    return np.array([1.0], dtype=np.float32)


# ============================================================
# Utilities
# ============================================================

def savefig(name):
    path = OUT_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    print(f"saved figure: {path}")


def evaluate_success(model, n_episodes=20, max_steps=999, seed=0):
    env = gym.make(ENV_ID)

    rewards = []
    lengths = []
    successes = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        total_reward = 0.0
        success = False

        for t in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += float(reward)

            if terminated:
                success = True
                break

            if truncated:
                break

        rewards.append(total_reward)
        lengths.append(t + 1)
        successes.append(success)

    env.close()

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "success_rate": float(np.mean(successes)),
        "mean_length": float(np.mean(lengths)),
    }


def rollout_for_plot(model, name, seed=0, max_steps=999):
    env = gym.make(ENV_ID)

    obs, info = env.reset(seed=seed)

    states = []
    actions = []
    rewards = []

    for t in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)

        states.append(obs.copy())
        actions.append(np.array(action).copy())

        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))

        if terminated or truncated:
            break

    env.close()

    states = np.asarray(states)
    actions = np.asarray(actions).reshape(-1, 1)
    rewards = np.asarray(rewards)

    plt.figure()
    plt.plot(states[:, 0], label="position")
    plt.plot(states[:, 1], label="velocity")
    plt.plot(actions[:, 0], label="action")
    plt.xlabel("time step")
    plt.title(f"Rollout: {name}")
    plt.legend()
    plt.grid(True)
    savefig(f"rollout_{name}.png")

    return {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "total_reward": float(np.sum(rewards)),
        "length": len(rewards),
    }


# ============================================================
# PPO baseline: PPO on true MountainCar reward
# ============================================================

def train_ppo_baseline(total_steps=100_000, seed=0):
    print("\n==============================")
    print("PPO baseline: PPO baseline on true environment reward")
    print("==============================")

    rng = np.random.default_rng(seed)

    venv = make_vec_env(
        ENV_ID,
        rng=rng,
        n_envs=8,
    )

    model = PPO(
        policy="MlpPolicy",
        env=venv,
        verbose=1,
        seed=seed,
        n_steps=512,
        batch_size=256,
        gamma=0.99,
        learning_rate=3e-4,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=[64, 64]),
    )

    model.learn(total_timesteps=total_steps)

    eval_env = gym.make(ENV_ID)
    mean_reward, std_reward = evaluate_policy(
        model,
        eval_env,
        n_eval_episodes=20,
        deterministic=True,
    )
    eval_env.close()

    success_stats = evaluate_success(model, n_episodes=20, seed=seed)

    print("\nPPO baseline evaluation:")
    print("mean reward:", mean_reward)
    print("std reward :", std_reward)
    print(success_stats)

    model.save(OUT_DIR / "ppo_true_reward")

    rollout_for_plot(model, "ppo_true_reward", seed=seed)
    plt.show()

    return model, success_stats


# ============================================================
# Expert demonstration collection for AIRL
# ============================================================

def collect_one_expert_trajectories(
    expert_fn,
    n_trajectories=40,
    horizon=200,
    seed=0,
    action_noise_std=0.03,
):
    """
    Converts scripted expert data into imitation.data.types.TrajectoryWithRew.

    AIRL documentation notes that the expert policy should be stochastic.
    We therefore add very small Gaussian noise to the deterministic expert actions.
    """
    rng = np.random.default_rng(seed)
    env = gym.make(ENV_ID)

    trajectories = []

    for ep in range(n_trajectories):
        obs, info = env.reset(seed=seed + ep)

        obs_list = [obs.astype(np.float32)]
        act_list = []
        rew_list = []
        info_list = []

        terminal = False

        for t in range(horizon):
            action = expert_fn(t).astype(np.float32)

            if action_noise_std > 0.0:
                action = action + rng.normal(
                    loc=0.0,
                    scale=action_noise_std,
                    size=action.shape,
                ).astype(np.float32)

            action = np.clip(action, -1.0, 1.0).astype(np.float32)

            next_obs, reward, terminated, truncated, info = env.step(action)

            act_list.append(action)
            rew_list.append(float(reward))
            info_list.append(info)
            obs_list.append(next_obs.astype(np.float32))

            obs = next_obs

            if terminated or truncated:
                terminal = True
                break

        traj = types.TrajectoryWithRew(
            obs=np.asarray(obs_list, dtype=np.float32),
            acts=np.asarray(act_list, dtype=np.float32),
            infos=np.asarray(info_list, dtype=object),
            terminal=terminal,
            rews=np.asarray(rew_list, dtype=np.float32),
        )

        trajectories.append(traj)

    env.close()
    return trajectories


def collect_demonstrations(
    dataset_name,
    n_trajectories_per_expert=40,
    horizon=200,
    seed=0,
):
    if dataset_name == "expert1":
        return collect_one_expert_trajectories(
            expert1,
            n_trajectories=n_trajectories_per_expert,
            horizon=horizon,
            seed=seed,
        )

    if dataset_name == "expert2":
        return collect_one_expert_trajectories(
            expert2,
            n_trajectories=n_trajectories_per_expert,
            horizon=horizon,
            seed=seed + 1000,
        )

    if dataset_name == "both":
        trajs1 = collect_one_expert_trajectories(
            expert1,
            n_trajectories=n_trajectories_per_expert,
            horizon=horizon,
            seed=seed,
        )
        trajs2 = collect_one_expert_trajectories(
            expert2,
            n_trajectories=n_trajectories_per_expert,
            horizon=horizon,
            seed=seed + 1000,
        )
        return trajs1 + trajs2

    raise ValueError("dataset_name must be one of: expert1, expert2, both")


def summarize_demonstrations(trajs, name):
    lengths = np.array([len(t.acts) for t in trajs])
    returns = np.array([np.sum(t.rews) for t in trajs])

    print(f"\nDemonstration dataset: {name}")
    print("number of trajectories:", len(trajs))
    print("mean trajectory length :", float(np.mean(lengths)))
    print("mean expert return    :", float(np.mean(returns)))
    print("std expert return     :", float(np.std(returns)))

    plt.figure()
    plt.hist(returns, bins=15)
    plt.xlabel("expert trajectory return")
    plt.ylabel("count")
    plt.title(f"Expert return distribution: {name}")
    plt.grid(True)
    savefig(f"expert_returns_{name}.png")


# ============================================================
# Reward learning: AIRL
# ============================================================

def train_airl_on_dataset(
    dataset_name,
    airl_steps=100_000,
    n_trajectories_per_expert=40,
    horizon=200,
    seed=0,
):
    print("\n==============================")
    print(f"Reward learning: AIRL with dataset = {dataset_name}")
    print("==============================")

    rng = np.random.default_rng(seed)

    demonstrations = collect_demonstrations(
        dataset_name=dataset_name,
        n_trajectories_per_expert=n_trajectories_per_expert,
        horizon=horizon,
        seed=seed,
    )

    summarize_demonstrations(demonstrations, dataset_name)

    venv = make_vec_env(
        ENV_ID,
        rng=rng,
        n_envs=8,
    )

    learner = PPO(
        policy="MlpPolicy",
        env=venv,
        verbose=0,
        seed=seed,
        n_steps=512,
        batch_size=256,
        gamma=0.99,
        learning_rate=3e-4,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=[64, 64]),
    )

    reward_net = BasicShapedRewardNet(
        observation_space=venv.observation_space,
        action_space=venv.action_space,
        normalize_input_layer=RunningNorm,
        reward_hid_sizes=(64, 64),
        potential_hid_sizes=(64, 64),
        use_state=True,
        use_action=True,
        use_next_state=False,
        use_done=False,
        discount_factor=0.99,
    )

    airl_trainer = AIRL(
        demonstrations=demonstrations,
        demo_batch_size=1024,
        gen_replay_buffer_capacity=4096,
        n_disc_updates_per_round=4,
        venv=venv,
        gen_algo=learner,
        reward_net=reward_net,
        allow_variable_horizon=True,
        gen_train_timesteps=1024,
        log_dir=str(OUT_DIR / f"airl_logs_{dataset_name}"),
    )

    airl_trainer.train(total_timesteps=airl_steps)

    stats = evaluate_success(learner, n_episodes=20, seed=seed)

    print(f"\nAIRL evaluation for dataset = {dataset_name}")
    print(stats)

    learner.save(OUT_DIR / f"airl_policy_{dataset_name}")

    rollout_for_plot(learner, f"airl_{dataset_name}", seed=seed)
    plot_learned_reward(airl_trainer, dataset_name)

    return learner, stats


def plot_learned_reward(airl_trainer, dataset_name):
    """
    Plots learned test reward over the state grid using action=0.
    This gives a visual sanity check of the learned reward landscape.
    """
    positions = np.linspace(-1.2, 0.6, 80)
    velocities = np.linspace(-0.07, 0.07, 80)

    P, V = np.meshgrid(positions, velocities)

    obs = np.stack([P.ravel(), V.ravel()], axis=1).astype(np.float32)
    acts = np.zeros((obs.shape[0], 1), dtype=np.float32)
    next_obs = obs.copy()
    dones = np.zeros((obs.shape[0],), dtype=bool)

    try:
        rewards = airl_trainer.reward_test.predict(
            obs,
            acts,
            next_obs,
            dones,
        )
    except Exception:
        rewards = airl_trainer.reward_train.predict(
            obs,
            acts,
            next_obs,
            dones,
        )

    R = rewards.reshape(P.shape)

    plt.figure()
    plt.contourf(P, V, R, levels=40)
    plt.colorbar(label="learned reward, action=0")
    plt.xlabel("position")
    plt.ylabel("velocity")
    plt.title(f"Learned reward landscape: {dataset_name}")
    savefig(f"learned_reward_{dataset_name}.png")


def run_airl_comparison(
    airl_steps=100_000,
    n_trajectories_per_expert=40,
    horizon=200,
    seed=0,
):
    results = {}

    for dataset_name in ["expert1", "expert2", "both"]:
        model, stats = train_airl_on_dataset(
            dataset_name=dataset_name,
            airl_steps=airl_steps,
            n_trajectories_per_expert=n_trajectories_per_expert,
            horizon=horizon,
            seed=seed,
        )
        results[dataset_name] = stats

    names = list(results.keys())
    rewards = [results[n]["mean_reward"] for n in names]
    success_rates = [results[n]["success_rate"] for n in names]

    plt.figure()
    plt.bar(names, rewards)
    plt.ylabel("mean true environment reward")
    plt.title("AIRL comparison: true reward")
    plt.grid(True, axis="y")
    savefig("airl_comparison_true_reward.png")

    plt.figure()
    plt.bar(names, success_rates)
    plt.ylabel("success rate")
    plt.title("AIRL comparison: success rate")
    plt.grid(True, axis="y")
    savefig("airl_comparison_success_rate.png")

    print("\n==============================")
    print("AIRL comparison summary")
    print("==============================")
    for name, stats in results.items():
        print(name, stats)

    plt.show()

    return results


# ============================================================
# Reward network inspection helper
# ============================================================

def inspect_airl_reward_net():
    print("\n==============================")
    print("AIRL reward and potential networks")
    print("==============================")

    print("""
In imitation.rewards.reward_nets:

1) BasicShapedRewardNet creates:
   - base_reward_net = BasicRewardNet(...)
   - potential_net = BasicPotentialMLP(...)

2) ShapedRewardNet.forward computes:
   base_reward_net_output
   + discount_factor * potential(next_state)
   - potential(state)

AIRL paper notation:
   f(s,a,s') = g(s,a) + gamma h(s') - h(s)

So in imitation:
   g -> BasicRewardNet
   h -> BasicPotentialMLP
   f -> ShapedRewardNet.forward(...)
""")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["ppo", "airl", "inspect", "all"],
        default="all",
    )

    parser.add_argument(
        "--ppo-steps",
        type=int,
        default=100_000,
    )

    parser.add_argument(
        "--airl-steps",
        type=int,
        default=100_000,
    )

    parser.add_argument(
        "--demo-trajs-per-expert",
        type=int,
        default=40,
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    th.set_num_threads(1)

    if args.mode in ["ppo", "all"]:
        train_ppo_baseline(
            total_steps=args.ppo_steps,
            seed=args.seed,
        )

    if args.mode in ["airl", "all"]:
        run_airl_comparison(
            airl_steps=args.airl_steps,
            n_trajectories_per_expert=args.demo_trajs_per_expert,
            horizon=args.horizon,
            seed=args.seed,
        )

    if args.mode in ["inspect", "all"]:
        inspect_airl_reward_net()


if __name__ == "__main__":
    main()
