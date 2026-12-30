#!/usr/bin/env python3

import argparse
import os
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import robotic as ry
import torch
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

print("ry version:", ry.__version__, ry.compiled())
print("torch version:", torch.__version__)


def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class RoboticGym(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    tau_env = 0.05   # one Gym step = 0.05 seconds
    tau_sim = 0.01   # physics step = 0.01 seconds
    render_mode = "human"

    def __init__(
        self,
        time_limit=3.0,
        withArm=False,
        withEEcontrol=False,
        sim_verbose=0,
        box_start=(0.1, 0.1, 0.7),
        random_reset=False,
    ):
        self.time_limit = time_limit
        self.withEEcontrol = withEEcontrol
        self.box_start = np.asarray(box_start, dtype=float)
        self.random_reset = random_reset
        self.time = 0.0
        self.viewSteps = False

        self.setup_config(withArm)
        self.q0 = self.C.getJointState()
        self.X0 = self.C.getFrameState()
        n = self.q0.size

        self.ee = self.C.getFrame("plate")
        self.box = self.C.getFrame("box")
        self.ee_p0 = self.ee.getPosition()

        self.observation_space = gym.spaces.Box(
            -2.0, +2.0, shape=(2 * n + 6,), dtype=np.float32
        )

        action_scale = 5.0
        action_dim = 3 if self.withEEcontrol else n
        self.action_space = gym.spaces.Box(
            -action_scale, +action_scale, shape=(action_dim,), dtype=np.float32
        )

        self.sim = ry.Simulation(self.C, ry.SimulationEngine.physx, verbose=sim_verbose)

    def __del__(self):
        if hasattr(self, "sim"):
            del self.sim
        if hasattr(self, "C"):
            del self.C

    def setup_config(self, withArm):
        self.C = ry.Config()

        if withArm:
            self.C.addFile(ry.raiPath("scenarios/pandaSingle.g"))
            self.C.setJointState([0.007], ["l_panda_finger_joint1"])
            self.C.setJointState([0.0], ["l_panda_joint2"])
            self.C.setJointState([0.7], ["l_panda_joint7"])
            gripper = "l_gripper"
        else:
            self.C.addFile(ry.raiPath("scenarios/ballFinger.g"))
            self.C.addFrame(
                "table",
                "",
                "shape: ssBox, pose: [0 0. .6], size: [2.1, 2.1, .1, .02], "
                "color: [.3, .3, .3], friction: .5",
            )
            self.C.getFrame("jointZ").setJoint(ry.JT.hingeZ, limits=[-3, 3])
            self.C.getFrame("base").setPosition([0.0, 0.0, 1.0])
            self.C.setJointState([0.0, 0.3, 0.0])
            gripper = "finger"

        self.C.addFrame("box") \
            .setShape(ry.ST.ssBox, size=[0.1, 0.1, 0.1, 0.005]) \
            .setColor([1, 0.5, 0]) \
            .setPosition(self.box_start) \
            .setMass(0.1) \
            .setAttributes({"friction": 0.5})

        self.C.addFrame("plate", gripper) \
            .setShape(ry.ST.ssBox, size=[0.02, 0.2, 0.36, 0.005]) \
            .setColor([0.5, 1, 0]) \
            .setRelativePosition([0, 0, -0.16]) \
            .setAttributes({"friction": 0.1})

        self.C.addFrame("target") \
            .setShape(ry.ST.marker, size=[0.1]) \
            .setColor([0, 1, 0]) \
            .setPosition([0.3, 0.3, 0.7])

    def step(self, action):
        if self.withEEcontrol:
            self.step_eeDelta(action)
        else:
            self.step_qDelta(action)

        self.time += self.tau_env
        observation = self.observation_fct()
        reward = self.reward_fct()

        terminated = False
        truncated = self.time >= self.time_limit
        info = {}
        return observation, reward, terminated, truncated, info

    def observation_fct(self):
        X, q, Xdot, qdot = self.sim.getState()
        box_pos = X[self.box.ID, :3]
        box_vel = Xdot[self.box.ID, 0]
        return np.concatenate((q, qdot, box_pos, box_vel), axis=0).astype(np.float32)

    def reward_fct(self):
        # targetDiff is the 3D vector between box and target.
        # negObjDistance is close to 0 near contact and negative when separated.
        targetDiff, _ = self.C.eval(ry.FS.positionDiff, ["box", "target"])
        negObjDistance, _ = self.C.eval(ry.FS.negDistance, ["plate", "box"])

        targetDiff = np.asarray(targetDiff).reshape(-1)
        negObjDistance = float(np.asarray(negObjDistance).reshape(-1)[0])

        d = np.linalg.norm(targetDiff[:2])

        # Dense goal reward. It is exactly 1 when box and target coincide.
        r_goal = np.exp(-25.0 * d * d)

        # Small shaping term: encourage plate-box contact, but keep total reward < 1 away from goal.
        contact = np.exp(np.clip(12.0 * negObjDistance, -10.0, 0.0))
        contact_bonus = 0.10 * (1.0 - r_goal) * contact

        return float(r_goal + contact_bonus)

    def step_qDelta(self, delta):
        sim_steps = int(self.tau_env / self.tau_sim)
        delta = np.asarray(delta, dtype=float).copy()
        delta[-1] *= 5.0

        for _ in range(sim_steps):
            q = self.sim.get_q()
            self.sim.step(q + self.tau_sim * delta, self.tau_sim, ry.ControlMode.position)
            if self.viewSteps:
                self.C.view()
                time.sleep(self.tau_sim)

    def step_eeDelta(self, delta):
        sim_steps = int(self.tau_env / self.tau_sim)
        delta = np.asarray(delta, dtype=float).copy()
        delta[-1] *= 5.0

        dx, dy, dtheta = self.tau_sim * delta

        komo = ry.KOMO()
        komo.setConfig(self.C, False)
        komo.setTiming(1, 1, 1.0, 0)

        for _ in range(sim_steps):
            pos = self.ee.getPosition() + np.array([dx, dy, 0.0])
            pos[2] = self.ee_p0[2]

            quat = self.ee.getQuaternion()
            w = ry.Quaternion().set(quat).getLog()
            w = [0.0, 0.0, w[2] + dtheta]
            quat = ry.Quaternion().setExp(w).asArr()

            komo.clearObjectives()
            komo.addControlObjective([], 0, 1e-1)
            komo.addObjective([], ry.FS.position, ["plate"], ry.OT.sos, [1e2], pos)
            komo.addObjective([], ry.FS.quaternion, ["plate"], ry.OT.sos, [1e2], quat)

            sol = ry.NLP_Solver(komo.nlp())
            sol.setOptions(stopInners=4, damping=1e-4, verbose=0)
            sol.solve()

            self.sim.step(komo.getPath()[0], self.tau_sim, ry.ControlMode.position)
            if self.viewSteps:
                self.C.view()
                time.sleep(self.tau_sim)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        X = self.X0.copy()
        X[self.box.ID, :3] = self.box_start

        if self.random_reset:
            X[self.box.ID, :2] += 0.25 * self.np_random.normal(size=2)

        self.time = 0.0
        self.sim.resetTime()
        self.sim.setState(X, self.q0)
        self.sim.resetSplineRef()

        return self.observation_fct(), {}

    def rollout(self, pi):
        self.viewSteps = True
        obs, _ = self.reset()
        t, R = 0, 0.0

        while True:
            action = pi(obs, t)
            obs, reward, terminated, truncated, _ = self.step(action)
            R += reward
            t += 1
            print("reward:", reward)
            if terminated or truncated:
                break

        print("total return:", R)
        self.viewSteps = False

    def render(self):
        self.C.view(False, f"RoboticGym time {self.time:.2f} / {self.time_limit}")
        if self.render_mode == "rgb_array":
            return self.C.view_getRgb()


def manual_push_policy(obs, t):
    """Simple hand-coded policy for the floating plate case."""
    n = (obs.size - 6) // 2
    q = obs[:n]
    box_xy = obs[2 * n:2 * n + 2]

    target_xy = np.array([0.3, 0.3])
    direction = target_xy - box_xy
    direction = direction / (np.linalg.norm(direction) + 1e-8)

    # First move behind the box; then push through the box toward the target.
    desired_xy = box_xy - 0.14 * direction if t < 20 else target_xy + 0.12 * direction

    action = np.zeros(n, dtype=np.float32)

    if n >= 2:
        action[:2] = np.clip(8.0 * (desired_xy - q[:2]), -3.0, 3.0)

    if n >= 3:
        theta_des = np.arctan2(direction[1], direction[0])
        action[2] = np.clip(2.0 * wrap_angle(theta_des - q[2]), -1.0, 1.0)

    return action


def manual_policy_demo():
    env = RoboticGym(time_limit=3.0, withArm=False, withEEcontrol=False, sim_verbose=0)
    env.rollout(manual_push_policy)
    env.C.view(True)


def manual_policy_rollout():
    env = RoboticGym(time_limit=3.0, withArm=False, withEEcontrol=False, sim_verbose=0)
    env.rollout(manual_push_policy)
    env.C.view(True)


def train_sac(
    name="base",
    runs=5,
    total_timesteps=100_000,
    withArm=False,
    withEEcontrol=False,
    box_start=(0.1, 0.1, 0.7),
    random_reset=False,
    sim_verbose=0,
    use_ppo=False,
):
    Path("models").mkdir(exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)
    Path("tensorboard").mkdir(exist_ok=True)

    for seed in range(runs):
        env = RoboticGym(
            time_limit=3.0,
            withArm=withArm,
            withEEcontrol=withEEcontrol,
            sim_verbose=sim_verbose,
            box_start=box_start,
            random_reset=random_reset,
        )
        env = Monitor(env)

        save_dir = f"./checkpoints/{name}/seed_{seed}"
        os.makedirs(save_dir, exist_ok=True)

        callback = CheckpointCallback(
            save_freq=10_000,
            save_path=save_dir,
            name_prefix="rl_model",
        )

        algo = PPO if use_ppo else SAC
        kwargs = dict(
            policy="MlpPolicy",
            env=env,
            gamma=0.99,
            learning_rate=3e-3,
            verbose=1,
            tensorboard_log="./tensorboard/",
            seed=seed,
        )

        if use_ppo:
            kwargs["n_steps"] = 1024

        model = algo(**kwargs)
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            tb_log_name=f"{name}_seed_{seed}",
        )

        final_path = f"./models/{name}_seed_{seed}_final"
        model.save(final_path)
        env.close()
        print(f"Saved final model to {final_path}.zip")


def show_policy(model_path, withArm=False, withEEcontrol=False, box_start=(0.1, 0.1, 0.7)):
    env = RoboticGym(
        time_limit=3.0,
        withArm=withArm,
        withEEcontrol=withEEcontrol,
        sim_verbose=0,
        box_start=box_start,
    )

    model = SAC.load(model_path, env=env)

    while True:
        pi = lambda obs, t: model.predict(obs, deterministic=True)[0]
        env.rollout(pi)
        if env.C.view(True) == ord("q"):
            break


def baseline_training():
    train_sac(
        name="base",
        runs=5,
        total_timesteps=100_000,
        withArm=False,
        withEEcontrol=False,
        box_start=(0.1, 0.1, 0.7),
        random_reset=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "rollout", "baseline", "train", "show"], default="rollout")
    parser.add_argument("--variant", choices=["base", "hard", "random", "arm_ee", "arm_joint"], default="base")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--model", type=str, default="./models/base_seed_0_final.zip")
    parser.add_argument("--sim-verbose", type=int, default=0)
    parser.add_argument("--ppo", action="store_true")
    args = parser.parse_args()

    configs = {
        "base": dict(withArm=False, withEEcontrol=False, box_start=(0.1, 0.1, 0.7), random_reset=False),
        "hard": dict(withArm=False, withEEcontrol=False, box_start=(0.45, 0.45, 0.7), random_reset=False),
        "random": dict(withArm=False, withEEcontrol=False, box_start=(0.1, 0.1, 0.7), random_reset=True),
        "arm_ee": dict(withArm=True, withEEcontrol=True, box_start=(0.1, 0.1, 0.7), random_reset=False),
        "arm_joint": dict(withArm=True, withEEcontrol=False, box_start=(0.1, 0.1, 0.7), random_reset=False),
    }

    if args.mode == "demo":
        manual_policy_demo()
    elif args.mode == "rollout":
        manual_policy_rollout()
    elif args.mode == "baseline":
        baseline_training()
    elif args.mode == "train":
        cfg = configs[args.variant]
        train_sac(
            name=args.variant,
            runs=args.runs,
            total_timesteps=args.steps,
            sim_verbose=args.sim_verbose,
            use_ppo=args.ppo,
            **cfg,
        )
    elif args.mode == "show":
        cfg = configs[args.variant]
        show_policy(
            args.model,
            withArm=cfg["withArm"],
            withEEcontrol=cfg["withEEcontrol"],
            box_start=cfg["box_start"],
        )


if __name__ == "__main__":
    main()
