import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Global settings
# ============================================================

SCREENSHOT_DIR = Path("results")
SCREENSHOT_DIR.mkdir(exist_ok=True)


# ============================================================
# Basic linear regression utilities
# ============================================================

def fit_linear_regression(Phi, Y, ridge=1e-8):
    """
    Ridge-regularized linear regression:

        min_W ||Phi W - Y||^2 + ridge ||W||^2
    """
    A = Phi.T @ Phi + ridge * np.eye(Phi.shape[1])
    B = Phi.T @ Y
    W = np.linalg.solve(A, B)
    return W


def predict_linear(Phi, W):
    return Phi @ W


def mse(Y_true, Y_pred):
    return np.mean((Y_true - Y_pred) ** 2)


def train_test_split(X, Y, train_ratio=0.8, seed=0):
    rng = np.random.default_rng(seed)
    indices = np.arange(X.shape[0])
    rng.shuffle(indices)

    n_train = int(train_ratio * X.shape[0])
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    return X[train_idx], X[test_idx], Y[train_idx], Y[test_idx]


# ============================================================
# Feature functions
# ============================================================

def features_state_action(data_input):
    """
    Used in parts (a) and (b).

    data_input columns:
        [position, velocity, action]

    Feature vector:
        [1, position, velocity, action, cos(3 position)]
    """
    p = data_input[:, 0:1]
    v = data_input[:, 1:2]
    u = data_input[:, 2:3]

    Phi = np.hstack([
        np.ones((data_input.shape[0], 1)),
        p,
        v,
        u,
        np.cos(3.0 * p)
    ])
    return Phi


def features_position_autoregression(data_input):
    """
    Used for position autoregression.

    data_input columns:
        [p_{t-1}, p_t, u_t]

    Feature vector:
        [1, p_{t-1}, p_t, u_t, cos(3 p_t)]
    """
    p_prev = data_input[:, 0:1]
    p_now = data_input[:, 1:2]
    u = data_input[:, 2:3]

    Phi = np.hstack([
        np.ones((data_input.shape[0], 1)),
        p_prev,
        p_now,
        u,
        np.cos(3.0 * p_now)
    ])
    return Phi


def features_inverse_dynamics(data_input):
    """
    Used for inverse dynamics.

    data_input columns:
        [q, qdot, qddot]

    Feature vector:
        [1, q, qdot, qddot, cos(3q)]
    """
    q = data_input[:, 0:1]
    qdot = data_input[:, 1:2]
    qddot = data_input[:, 2:3]

    Phi = np.hstack([
        np.ones((data_input.shape[0], 1)),
        q,
        qdot,
        qddot,
        np.cos(3.0 * q)
    ])
    return Phi


# ============================================================
# Plot helper
# ============================================================

def save_show(fig, filename):
    path = SCREENSHOT_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    print(f"Saved figure: {path}")


# ============================================================
# Control policies for data collection
# ============================================================

def choose_action(t, env, policy="sinusoidal"):
    """
    Returns a valid MountainCarContinuous action with shape (1,).
    """
    if policy == "sinusoidal":
        # Baseline sinusoidal exploration policy
        u = np.sin(0.01 * t)

    elif policy == "random":
        # Completely random actions
        u = env.action_space.sample()[0]

    elif policy == "piecewise_random":
        # Structured exploration:
        # action stays constant-ish for short blocks
        block = 25
        u = np.sin(0.73 * (t // block) + 1.31)

    elif policy == "multi_sine":
        # Multiple frequencies combined
        u = (
            0.5 * np.sin(0.03 * t)
            + 0.3 * np.sin(0.11 * t + 0.7)
            + 0.2 * np.sin(0.23 * t + 1.4)
        )

    else:
        raise ValueError(f"Unknown policy: {policy}")

    u = np.clip(u, -1.0, 1.0)
    return np.array([u], dtype=np.float32)


# ============================================================
# Data collection for parts (a) and (b)
# ============================================================

def collect_state_action_data(n_data=1000, policy="sinusoidal", render=False):
    """
    Collects data for learning:

        [x_t, u_t] -> x_{t+1}

    where:
        x_t = [position_t, velocity_t]
        u_t = [action_t]

    data_input columns:
        [position_t, velocity_t, action_t]

    data_target columns:
        [position_{t+1}, velocity_{t+1}]
    """
    render_mode = "human" if render else None
    env = gym.make("MountainCarContinuous-v0", render_mode=render_mode)

    x_dim = env.observation_space.shape[0]
    u_dim = env.action_space.shape[0]

    data_input = []
    data_target = []

    x_state, info = env.reset()

    for t in range(n_data):
        u_controls = choose_action(t, env, policy=policy)

        x_prev = x_state.copy()
        x_state, reward, terminated, truncated, info = env.step(u_controls)

        data_input.append(np.concatenate([x_prev, u_controls]))
        data_target.append(x_state.copy())

        if terminated or truncated:
            x_state, info = env.reset()

    env.close()

    return np.array(data_input), np.array(data_target)


# ============================================================
# Forward dynamics
# ============================================================

def forward_dynamics():
    print("\n==============================")
    print("Forward dynamics: Forward dynamics regression")
    print("==============================")

    data_input, data_target = collect_state_action_data(
        n_data=1000,
        policy="sinusoidal",
        render=False
    )

    print("input data shape :", data_input.shape)
    print("target data shape:", data_target.shape)

    Phi = features_state_action(data_input)

    Phi_train, Phi_test, Y_train, Y_test = train_test_split(
        Phi,
        data_target,
        train_ratio=0.8,
        seed=0
    )

    W = fit_linear_regression(Phi_train, Y_train)

    Y_pred_train = predict_linear(Phi_train, W)
    Y_pred_test = predict_linear(Phi_test, W)

    train_mse = mse(Y_train, Y_pred_train)
    test_mse = mse(Y_test, Y_pred_test)

    print("Train MSE:", train_mse)
    print("Test MSE :", test_mse)

    # Plot position prediction
    fig1 = plt.figure()
    plt.plot(Y_test[:200, 0], label="true position")
    plt.plot(Y_pred_test[:200, 0], label="predicted position")
    plt.xlabel("test sample")
    plt.ylabel("position")
    plt.title("Forward dynamics: Next position prediction")
    plt.legend()
    plt.grid(True)
    save_show(fig1, "forward_dynamics_position_prediction.png")

    # Plot velocity prediction
    fig2 = plt.figure()
    plt.plot(Y_test[:200, 1], label="true velocity")
    plt.plot(Y_pred_test[:200, 1], label="predicted velocity")
    plt.xlabel("test sample")
    plt.ylabel("velocity")
    plt.title("Forward dynamics: Next velocity prediction")
    plt.legend()
    plt.grid(True)
    save_show(fig2, "forward_dynamics_velocity_prediction.png")

    plt.show()


# ============================================================
# Exploratory data collection
# ============================================================

def exploration():
    print("\n==============================")
    print("Exploration: Better data generation / exploration")
    print("==============================")

    policies = ["sinusoidal", "piecewise_random", "multi_sine", "random"]
    results = {}

    for policy in policies:
        data_input, data_target = collect_state_action_data(
            n_data=3000,
            policy=policy,
            render=False
        )

        Phi = features_state_action(data_input)

        Phi_train, Phi_test, Y_train, Y_test = train_test_split(
            Phi,
            data_target,
            train_ratio=0.8,
            seed=0
        )

        W = fit_linear_regression(Phi_train, Y_train)
        Y_pred_test = predict_linear(Phi_test, W)

        test_mse = mse(Y_test, Y_pred_test)
        results[policy] = test_mse

        print(f"{policy:16s} Test MSE: {test_mse:.10f}")

        # State coverage plot
        fig = plt.figure()
        plt.scatter(data_input[:, 0], data_input[:, 1], s=4)
        plt.xlabel("position")
        plt.ylabel("velocity")
        plt.title(f"Exploration: State coverage with {policy}")
        plt.grid(True)
        save_show(fig, f"exploration_state_coverage_{policy}.png")

    # MSE comparison plot
    fig_mse = plt.figure()
    names = list(results.keys())
    values = [results[name] for name in names]
    plt.bar(names, values)
    plt.ylabel("test MSE")
    plt.title("Exploration: Test MSE comparison")
    plt.xticks(rotation=20)
    plt.grid(True, axis="y")
    save_show(fig_mse, "exploration_mse_comparison.png")

    plt.show()


# ============================================================
# Data collection for autoregression
# ============================================================

def collect_position_autoregression_data(
    n_data=3000,
    policy="piecewise_random",
    render=False
):
    """
    Collects data when only position is observed.

    Input:
        [p_{t-1}, p_t, u_t]

    Target:
        [p_{t+1}]
    """
    render_mode = "human" if render else None
    env = gym.make("MountainCarContinuous-v0", render_mode=render_mode)

    data_input = []
    data_target = []

    x_state, info = env.reset()
    p_prev = None

    for t in range(n_data):
        p_now = x_state[0]
        u_controls = choose_action(t, env, policy=policy)

        x_next, reward, terminated, truncated, info = env.step(u_controls)
        p_next = x_next[0]

        if p_prev is not None:
            data_input.append(np.array([p_prev, p_now, u_controls[0]]))
            data_target.append(np.array([p_next]))

        p_prev = p_now
        x_state = x_next

        if terminated or truncated:
            x_state, info = env.reset()
            p_prev = None

    env.close()

    return np.array(data_input), np.array(data_target)


# ============================================================
# Position autoregression
# ============================================================

def autoregression():
    print("\n==============================")
    print("Autoregression: Autoregression with position only")
    print("==============================")

    data_input, data_target = collect_position_autoregression_data(
        n_data=3000,
        policy="piecewise_random",
        render=False
    )

    print("autoregression input shape :", data_input.shape)
    print("autoregression target shape:", data_target.shape)

    Phi = features_position_autoregression(data_input)

    Phi_train, Phi_test, Y_train, Y_test = train_test_split(
        Phi,
        data_target,
        train_ratio=0.8,
        seed=0
    )

    W = fit_linear_regression(Phi_train, Y_train)
    Y_pred_test = predict_linear(Phi_test, W)

    test_mse = mse(Y_test, Y_pred_test)
    print("Autoregression Test MSE:", test_mse)

    fig = plt.figure()
    plt.plot(Y_test[:200, 0], label="true next position")
    plt.plot(Y_pred_test[:200, 0], label="predicted next position")
    plt.xlabel("test sample")
    plt.ylabel("position")
    plt.title("Autoregression: Next position prediction")
    plt.legend()
    plt.grid(True)
    save_show(fig, "autoregression_next_position_prediction.png")

    plt.show()


# ============================================================
# Data collection for inverse dynamics
# ============================================================

def collect_inverse_dynamics_data(
    n_data=5000,
    policy="piecewise_random",
    render=False
):
    """
    Learns inverse dynamics:

        [q, qdot, qddot] -> u

    Here:
        q = position
        qdot = velocity
        qddot = velocity_next - velocity_current
    """
    render_mode = "human" if render else None
    env = gym.make("MountainCarContinuous-v0", render_mode=render_mode)

    data_input = []
    data_target = []

    x_state, info = env.reset()

    for t in range(n_data):
        q = x_state[0]
        qdot = x_state[1]

        u_controls = choose_action(t, env, policy=policy)

        x_next, reward, terminated, truncated, info = env.step(u_controls)

        qdot_next = x_next[1]
        qddot = qdot_next - qdot

        data_input.append(np.array([q, qdot, qddot]))
        data_target.append(np.array([u_controls[0]]))

        x_state = x_next

        if terminated or truncated:
            x_state, info = env.reset()

    env.close()

    return np.array(data_input), np.array(data_target)


# ============================================================
# Inverse dynamics and PD control
# ============================================================

def inverse_dynamics(render=False):
    print("\n==============================")
    print("Inverse dynamics: Inverse dynamics + PD behavior")
    print("==============================")

    data_input, data_target = collect_inverse_dynamics_data(
        n_data=5000,
        policy="piecewise_random",
        render=False
    )

    print("inverse dynamics input shape :", data_input.shape)
    print("inverse dynamics target shape:", data_target.shape)

    Phi = features_inverse_dynamics(data_input)

    Phi_train, Phi_test, Y_train, Y_test = train_test_split(
        Phi,
        data_target,
        train_ratio=0.8,
        seed=0
    )

    W_inv = fit_linear_regression(Phi_train, Y_train)
    Y_pred_test = predict_linear(Phi_test, W_inv)

    inverse_mse = mse(Y_test, Y_pred_test)
    print("Inverse dynamics Test MSE:", inverse_mse)

    # Now use the learned inverse dynamics model with PD behavior
    env = gym.make(
        "MountainCarContinuous-v0",
        render_mode="human" if render else None
    )

    x_state, info = env.reset()

    q_star = 2.0
    tau = 50.0
    xi = 0.9
    m = 1.0

    kp = m / (tau ** 2)
    kd = 2.0 * m * xi / tau

    print("PD parameters:")
    print("q_star =", q_star)
    print("kp     =", kp)
    print("kd     =", kd)

    trajectory = []

    for t in range(500):
        q = x_state[0]
        qdot = x_state[1]

        qddot_desired = kp * (q_star - q) - kd * qdot

        inverse_input = np.array([[q, qdot, qddot_desired]])
        Phi_inv = features_inverse_dynamics(inverse_input)

        u = predict_linear(Phi_inv, W_inv)[0, 0]
        u = np.clip(u, -1.0, 1.0)

        action = np.array([u], dtype=np.float32)

        x_state, reward, terminated, truncated, info = env.step(action)

        trajectory.append([x_state[0], x_state[1], u, qddot_desired])

        if terminated or truncated:
            print("Episode ended at step:", t)
            break

    env.close()

    trajectory = np.array(trajectory)

    fig = plt.figure()
    plt.plot(trajectory[:, 0], label="position q")
    plt.plot(trajectory[:, 1], label="velocity qdot")
    plt.plot(trajectory[:, 2], label="control u")
    plt.xlabel("time step")
    plt.title("Inverse dynamics: PD behavior using learned inverse dynamics")
    plt.legend()
    plt.grid(True)
    save_show(fig, "inverse_dynamics_pd_trajectory.png")

    fig2 = plt.figure()
    plt.plot(trajectory[:, 3], label="desired acceleration qddot*")
    plt.xlabel("time step")
    plt.ylabel("qddot*")
    plt.title("Inverse dynamics: Desired acceleration")
    plt.legend()
    plt.grid(True)
    save_show(fig2, "inverse_dynamics_desired_acceleration.png")

    plt.show()


# ============================================================
# Command line interface
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=["forward", "exploration", "autoregression", "inverse", "all"],
        help="Experiment to run"
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Show Gymnasium simulation window for inverse dynamics"
    )

    args = parser.parse_args()

    if args.mode == "forward":
        forward_dynamics()
    elif args.mode == "exploration":
        exploration()
    elif args.mode == "autoregression":
        autoregression()
    elif args.mode == "inverse":
        inverse_dynamics(render=args.render)
    elif args.mode == "all":
        forward_dynamics()
        exploration()
        autoregression()
        inverse_dynamics(render=args.render)


if __name__ == "__main__":
    main()
