import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Settings
# ============================================================

OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)


# ============================================================
# Scripted expert policy
# ============================================================

def expert(t):
    """
    Time-based expert policy.
    It is not a real state-feedback policy because it ignores the state.
    """
    if t < 50:
        return np.array([-1.0], dtype=np.float32)
    elif t < 100:
        return np.array([1.0], dtype=np.float32)
    return np.array([0.0], dtype=np.float32)


# ============================================================
# Feature map and linear regression policy
# ============================================================

def feature_map(states):
    """
    states: shape (N, 2) or (2,)
    state = [position, velocity]

    We use nonlinear features so that linear regression can represent
    a more flexible policy.
    """
    states = np.asarray(states, dtype=np.float64)

    if states.ndim == 1:
        states = states[None, :]

    p = states[:, 0:1]
    v = states[:, 1:2]

    # Scale velocity because its numerical range is small.
    vs = 10.0 * v

    Phi = np.hstack([
        np.ones((states.shape[0], 1)),
        p,
        vs,
        p ** 2,
        vs ** 2,
        p * vs,
        p ** 3,
        vs ** 3,
        np.sin(3.0 * p),
        np.cos(3.0 * p),
    ])

    return Phi


def fit_ridge_regression(X, Y, ridge=1e-6):
    """
    Solves:
        min_W ||Phi W - Y||^2 + ridge ||W||^2
    """
    Phi = feature_map(X)

    A = Phi.T @ Phi + ridge * np.eye(Phi.shape[1])
    B = Phi.T @ Y

    W = np.linalg.solve(A, B)
    return W


def predict_action(W, state):
    """
    Learned policy:
        pi_theta(state) -> action
    """
    Phi = feature_map(state)
    action = Phi @ W
    action = np.clip(action, -1.0, 1.0)
    return action.ravel().astype(np.float32)


def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


# ============================================================
# Data collection
# ============================================================

def reset_env(env, init_options=None):
    if init_options is None:
        return env.reset()
    return env.reset(options=init_options)


def collect_expert_dataset(
    n_episodes=200,
    horizon=200,
    init_options=None,
    seed=0,
):
    """
    Collect behavior cloning dataset from the time-based expert.

    Input:
        state x_t = [position, velocity]

    Target:
        expert action u_t
    """
    env = gym.make("MountainCarContinuous-v0")
    rng = np.random.default_rng(seed)

    X = []
    Y = []

    for ep in range(n_episodes):
        state, info = reset_env(env, init_options=init_options)

        for t in range(horizon):
            action = expert(t)

            X.append(state.copy())
            Y.append(action.copy())

            state, reward, terminated, truncated, info = env.step(action)

            if terminated or truncated:
                break

    env.close()

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    return X, Y


def train_test_split(X, Y, train_ratio=0.8, seed=0):
    rng = np.random.default_rng(seed)

    indices = np.arange(len(X))
    rng.shuffle(indices)

    n_train = int(train_ratio * len(X))

    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    return X[train_idx], X[test_idx], Y[train_idx], Y[test_idx]


def train_policy(X, Y, ridge=1e-6, seed=0):
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, seed=seed)

    W = fit_ridge_regression(X_train, Y_train, ridge=ridge)

    Y_pred_train = feature_map(X_train) @ W
    Y_pred_test = feature_map(X_test) @ W

    Y_pred_train = np.clip(Y_pred_train, -1.0, 1.0)
    Y_pred_test = np.clip(Y_pred_test, -1.0, 1.0)

    stats = {
        "train_mse": mse(Y_train, Y_pred_train),
        "test_mse": mse(Y_test, Y_pred_test),
        "train_mae": mae(Y_train, Y_pred_train),
        "test_mae": mae(Y_test, Y_pred_test),
    }

    return W, stats, (X_test, Y_test, Y_pred_test)


# ============================================================
# Evaluation
# ============================================================

def rollout_learned_policy(
    W,
    init_options=None,
    max_steps=200,
    render=False,
):
    render_mode = "human" if render else None
    env = gym.make("MountainCarContinuous-v0", render_mode=render_mode)

    state, info = reset_env(env, init_options=init_options)

    states = []
    actions = []
    rewards = []

    success = False

    for t in range(max_steps):
        action = predict_action(W, state)

        states.append(state.copy())
        actions.append(action.copy())

        state, reward, terminated, truncated, info = env.step(action)

        rewards.append(reward)

        if terminated:
            success = True
            break

        if truncated:
            break

    env.close()

    return {
        "success": success,
        "steps": len(actions),
        "total_reward": float(np.sum(rewards)),
        "states": np.asarray(states),
        "actions": np.asarray(actions),
        "rewards": np.asarray(rewards),
    }


def rollout_expert(
    init_options=None,
    max_steps=200,
    render=False,
):
    render_mode = "human" if render else None
    env = gym.make("MountainCarContinuous-v0", render_mode=render_mode)

    state, info = reset_env(env, init_options=init_options)

    states = []
    actions = []
    rewards = []

    success = False

    for t in range(max_steps):
        action = expert(t)

        states.append(state.copy())
        actions.append(action.copy())

        state, reward, terminated, truncated, info = env.step(action)

        rewards.append(reward)

        if terminated:
            success = True
            break

        if truncated:
            break

    env.close()

    return {
        "success": success,
        "steps": len(actions),
        "total_reward": float(np.sum(rewards)),
        "states": np.asarray(states),
        "actions": np.asarray(actions),
        "rewards": np.asarray(rewards),
    }


def evaluate_policy(
    W,
    n_episodes=30,
    init_options=None,
    max_steps=200,
):
    successes = []
    rewards = []
    steps = []

    for ep in range(n_episodes):
        result = rollout_learned_policy(
            W,
            init_options=init_options,
            max_steps=max_steps,
            render=False,
        )

        successes.append(result["success"])
        rewards.append(result["total_reward"])
        steps.append(result["steps"])

    return {
        "success_rate": float(np.mean(successes)),
        "avg_reward": float(np.mean(rewards)),
        "avg_steps": float(np.mean(steps)),
    }


# ============================================================
# Plot helpers
# ============================================================

def savefig(name):
    path = OUT_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    print("saved:", path)


def plot_dataset(X, Y, title, filename):
    plt.figure()
    plt.scatter(X[:, 0], X[:, 1], c=Y[:, 0], s=5)
    plt.xlabel("position")
    plt.ylabel("velocity")
    plt.title(title)
    plt.colorbar(label="expert action")
    plt.grid(True)
    savefig(filename)


def plot_prediction(Y_true, Y_pred, title, filename):
    plt.figure()
    plt.plot(Y_true[:400, 0], label="expert action")
    plt.plot(Y_pred[:400, 0], label="predicted action")
    plt.xlabel("test sample")
    plt.ylabel("action")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    savefig(filename)


def plot_rollout(result, title, filename):
    states = result["states"]
    actions = result["actions"]

    t = np.arange(len(actions))

    plt.figure()
    plt.plot(t, states[:, 0], label="position")
    plt.plot(t, states[:, 1], label="velocity")
    plt.plot(t, actions[:, 0], label="action")
    plt.xlabel("time step")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    savefig(filename)


# ============================================================
# Behavior cloning
# ============================================================

def behavior_cloning():
    print("\n==============================")
    print("Behavior cloning: Behavior cloning")
    print("==============================")

    X, Y = collect_expert_dataset(
        n_episodes=200,
        horizon=200,
        init_options=None,
        seed=0,
    )

    print("dataset states shape :", X.shape)
    print("dataset actions shape:", Y.shape)

    W, stats, test_data = train_policy(X, Y, ridge=1e-6, seed=0)
    X_test, Y_test, Y_pred_test = test_data

    print("Achieved imitation losses:")
    print("train MSE:", stats["train_mse"])
    print("test  MSE:", stats["test_mse"])
    print("train MAE:", stats["train_mae"])
    print("test  MAE:", stats["test_mae"])

    plot_dataset(
        X,
        Y,
        "Behavior cloning: Expert dataset",
        "behavior_cloning_expert_dataset.png",
    )

    plot_prediction(
        Y_test,
        Y_pred_test,
        "Behavior cloning: Expert action vs predicted action",
        "behavior_cloning_action_prediction.png",
    )

    default_eval = evaluate_policy(W, n_episodes=30, init_options=None)
    print("Default-start validation:")
    print(default_eval)

    default_rollout = rollout_learned_policy(W, init_options=None)
    plot_rollout(
        default_rollout,
        "Behavior cloning: Learned policy rollout, default start",
        "behavior_cloning_default_rollout.png",
    )

    plt.show()

    return W


# ============================================================
# Policy evaluation
# ============================================================

def policy_evaluation():
    print("\n==============================")
    print("Policy evaluation: Validate learned policy")
    print("==============================")

    X, Y = collect_expert_dataset(
        n_episodes=200,
        horizon=200,
        init_options=None,
        seed=0,
    )

    W, stats, test_data = train_policy(X, Y, ridge=1e-6, seed=0)

    print("Imitation loss used for validation:")
    print("test MSE:", stats["test_mse"])
    print("test MAE:", stats["test_mae"])

    default_eval = evaluate_policy(
        W,
        n_episodes=30,
        init_options=None,
        max_steps=200,
    )

    ood_options = {"low": 0.1, "high": 0.4}

    ood_eval = evaluate_policy(
        W,
        n_episodes=30,
        init_options=ood_options,
        max_steps=200,
    )

    print("\nValidation from default initial distribution:")
    print(default_eval)

    print("\nValidation from OOD initial distribution reset(options={'low':0.1, 'high':0.4}):")
    print(ood_eval)

    default_rollout = rollout_learned_policy(W, init_options=None)
    ood_rollout = rollout_learned_policy(W, init_options=ood_options)

    plot_rollout(
        default_rollout,
        "Policy evaluation: Learned policy, default start",
        "policy_evaluation_default_start_rollout.png",
    )

    plot_rollout(
        ood_rollout,
        "Policy evaluation: Learned policy, OOD start",
        "policy_evaluation_ood_start_rollout.png",
    )

    plt.show()

    return W


# ============================================================
# DAgger: DAgger
# ============================================================

def collect_dagger_dataset_iteration(
    W,
    beta,
    n_episodes=30,
    horizon=200,
    init_options=None,
    seed=0,
):
    """
    One DAgger data collection iteration.

    At every visited state:
        label = expert(t)

    But the executed action is:
        expert(t) with probability beta
        learned_policy(state) with probability 1-beta
    """
    env = gym.make("MountainCarContinuous-v0")
    rng = np.random.default_rng(seed)

    X = []
    Y = []

    for ep in range(n_episodes):
        state, info = reset_env(env, init_options=init_options)

        for t in range(horizon):
            label_action = expert(t)

            X.append(state.copy())
            Y.append(label_action.copy())

            if W is None or rng.random() < beta:
                executed_action = label_action
            else:
                executed_action = predict_action(W, state)

            state, reward, terminated, truncated, info = env.step(executed_action)

            if terminated or truncated:
                break

    env.close()

    return np.asarray(X), np.asarray(Y)


def run_dagger(
    n_iterations=6,
    n_episodes_per_iteration=40,
    horizon=200,
    seed=0,
):
    print("\n==============================")
    print("DAgger: DAgger")
    print("==============================")

    X_all = []
    Y_all = []

    W = None
    log = []

    for i in range(1, n_iterations + 1):
        # Simple parameter-free DAgger choice:
        # beta_1 = 1, beta_i = 0 for i > 1
        beta = 1.0 if i == 1 else 0.0

        X_i, Y_i = collect_dagger_dataset_iteration(
            W=W,
            beta=beta,
            n_episodes=n_episodes_per_iteration,
            horizon=horizon,
            init_options=None,
            seed=seed + i,
        )

        X_all.append(X_i)
        Y_all.append(Y_i)

        X_train_all = np.vstack(X_all)
        Y_train_all = np.vstack(Y_all)

        W, stats, _ = train_policy(
            X_train_all,
            Y_train_all,
            ridge=1e-6,
            seed=seed,
        )

        default_eval = evaluate_policy(
            W,
            n_episodes=20,
            init_options=None,
            max_steps=horizon,
        )

        ood_eval = evaluate_policy(
            W,
            n_episodes=20,
            init_options={"low": 0.1, "high": 0.4},
            max_steps=horizon,
        )

        row = {
            "iteration": i,
            "beta": beta,
            "n_data": len(X_train_all),
            "test_mse": stats["test_mse"],
            "default_success": default_eval["success_rate"],
            "ood_success": ood_eval["success_rate"],
            "default_reward": default_eval["avg_reward"],
            "ood_reward": ood_eval["avg_reward"],
        }

        log.append(row)

        print(
            f"iter={i:02d} beta={beta:.1f} "
            f"n_data={row['n_data']:05d} "
            f"test_mse={row['test_mse']:.6f} "
            f"default_success={row['default_success']:.2f} "
            f"ood_success={row['ood_success']:.2f}"
        )

    return W, log


def dagger():
    W_dagger, log = run_dagger(
        n_iterations=6,
        n_episodes_per_iteration=40,
        horizon=200,
        seed=0,
    )

    iterations = np.array([r["iteration"] for r in log])
    test_mse = np.array([r["test_mse"] for r in log])
    default_success = np.array([r["default_success"] for r in log])
    ood_success = np.array([r["ood_success"] for r in log])

    plt.figure()
    plt.plot(iterations, test_mse, marker="o")
    plt.xlabel("DAgger iteration")
    plt.ylabel("test MSE")
    plt.title("DAgger: DAgger imitation loss")
    plt.grid(True)
    savefig("dagger_loss.png")

    plt.figure()
    plt.plot(iterations, default_success, marker="o", label="default start")
    plt.plot(iterations, ood_success, marker="o", label="OOD start")
    plt.xlabel("DAgger iteration")
    plt.ylabel("success rate")
    plt.title("DAgger: DAgger success rate")
    plt.legend()
    plt.grid(True)
    savefig("dagger_success_rate.png")

    default_rollout = rollout_learned_policy(W_dagger, init_options=None)
    ood_rollout = rollout_learned_policy(W_dagger, init_options={"low": 0.1, "high": 0.4})

    plot_rollout(
        default_rollout,
        "DAgger: DAgger policy, default start",
        "dagger_default_rollout.png",
    )

    plot_rollout(
        ood_rollout,
        "DAgger: DAgger policy, OOD start",
        "dagger_ood_rollout.png",
    )

    plt.show()

    return W_dagger


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        nargs="?",
        default="all",
        choices=["bc", "evaluate", "dagger", "all"],
        help="Experiment to run",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render one learned rollout after training.",
    )

    args = parser.parse_args()

    if args.mode == "bc":
        W = behavior_cloning()
    elif args.mode == "evaluate":
        W = policy_evaluation()
    elif args.mode == "dagger":
        W = dagger()
    elif args.mode == "all":
        W = behavior_cloning()
        policy_evaluation()
        W = dagger()
    else:
        raise ValueError("Unknown experiment.")

    if args.render:
        print("\nRendering one learned policy rollout...")
        rollout_learned_policy(W, init_options=None, render=True)


if __name__ == "__main__":
    main()

