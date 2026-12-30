import numpy as np
import torch
import argparse
import os

from robotic_env import *
from privileged_teacher import *
from learning_models import *

import utils
import td3_bc

def generateData(n):
    teacher = PrivilegedTeacher()
    dataset = teacher.generate_data(n, verbose=0)
    dataset = np.array(dataset)
    np.save('dataset.npy', dataset, allow_pickle=True)

def displayData():
    dataset = np.load('dataset.npy', allow_pickle=True)[0]
    render_data(dataset)

def load_data(n=10):
    dataset = np.load(f'dataset_eeDelta-{n}.npy', allow_pickle=True)[0]
    for k,v in dataset.items():
        print(f'dataset {k}: shape={v.shape} min={v.min()} max={v.max()} mean={v.mean()} std={v.std()}')
    return dataset

def env_make():
    env = RoboticGym(time_limit=3., withArm=True, controlMode='eeDelta', random_reset=True, sim_verbose=0)
    return env

###############################################################################

def eval_policy(policy, seed, state_mean, state_std, eval_episodes=10):
    eval_env = env_make()
    
    avg_return = 0.
    eval_env.viewSteps = True
    for i in range(eval_episodes):
        state, _ = eval_env.reset(seed=seed + i)
        done = False
        while not done:
            # state = (state.reshape(1,-1) - state_mean)/state_std
            action = policy(state)
            state, reward,  terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
            avg_return += reward
        eval_env.viewSteps = False

    avg_return /= eval_episodes
    # d4rl_score = eval_env.get_normalized_score(avg_reward) * 100

    print("---------------------------------------")
    print(f"Evaluation over {eval_episodes} episodes (seed={seed}): {avg_return:.3f}")
    print("---------------------------------------")
    return avg_return

###############################################################################

class OpenLoopPolicy:
    def __init__(self, A):
        self.A = A

    def reset(self, i):
        self.i = i
        self.t = 0

    def next_action(self):
        a = self.A[self.i,self.t,:]
        # print('policy:', self.i, self.t, a)
        if self.t+1 < self.A.shape[1]:
            self.t += 1
        return a

def replay_demonstrations():
    dataset = load_data(n=200)
    seed = dataset['episode_seed'].flatten()
    n = len(seed)
    A: np.array = np.array(dataset['actions'])
    A = A.reshape(n,-1,7)
    pi = OpenLoopPolicy(A)

    for i in range(n):
        pi.reset(i)
        policy = lambda state: pi.next_action()
        R = eval_policy(policy, (seed[i]), 0., 1., 1)

###############################################################################

def train_behavior_cloning():
    dataset = load_data(n=200)

    S: np.array = dataset['observations'][:, 14:]
    A: np.array = dataset['actions']

    # Normalize to gaussian
    # action_mean = A.mean(axis=0, keepdims=True)
    # action_scale = A.std(axis=0, keepdims=True)
    # # action_scale = .1
    # A = (A-action_mean)/action_scale

    # Normalize min max
    action_min, action_max = A.min(axis=0), A.max(axis=0)
    action_scale = action_max - action_min
    A = 2*(A - action_min)/action_scale - 1
    s_min, s_max = S.min(axis=0), S.max(axis=0)
    s_scale = s_max - s_min
    S = 2*(S-s_min)/s_scale - 1

    print(f'actions min={A.min()} max={A.max()} std={A.std()}')

    pi = FullyConnectedModel([S.shape[1], 256, 256, A.shape[1]])
    learner = Learner(pi, learning_rate=3e-4, weight_decay=1e-4)
    learner.set_data(S, A, batch_size=100)
    device = learner.device
    
    while learner.epoch<1000:

        for _ in range(100):
            learner.train(n_epochs=1)

        # policy = lambda state: (action_scale * pi.predict(torch.from_numpy(state).to(device=device)) + action_mean).flatten()
        # policy = lambda state: (0.5*action_scale*(pi.predict(torch.from_numpy(2*(state[:20]-s_min)/s_scale-1).to(device=device)) + 1)+action_min).flatten()
        policy = lambda state: (0.5*action_scale*(pi.predict(torch.from_numpy(2*(state[14:]-s_min)/s_scale-1).to(device=device)) + 1)+action_min).flatten()
        # policy = lambda state: (0.5*action_scale*(pi.predict(torch.from_numpy(state[:, 14:]).to(device=device)) + 1)+action_min).flatten()
        R = eval_policy(policy, 0, 0., 1.)
        learner.writer.add_scalar('return', R, learner.epoch)

###############################################################################

def train_offline_policy():
    
    parser = argparse.ArgumentParser()
    # Experiment
    parser.add_argument("--policy", default="TD3_BC")               # Policy name
    parser.add_argument("--seed", default=0, type=int)              # Sets Gym, PyTorch and Numpy seeds
    parser.add_argument("--eval_freq", default=1e4, type=int)       # How often (time steps) we evaluate
    parser.add_argument("--max_timesteps", default=1e6, type=int)   # Max time steps to run environment
    parser.add_argument("--save_model", default=True)               # Save model and optimizer parameters
    parser.add_argument("--load_model", default="")                 # Model load file name, "" doesn't load, "default" uses file_name
    # TD3
    # parser.add_argument("--expl_noise", default=0.1)                # Std of Gaussian exploration noise
    parser.add_argument("--batch_size", default=100, type=int)      # Batch size for both actor and critic
    parser.add_argument("--discount", default=0.99)                 # Discount factor
    parser.add_argument("--tau", default=0.005)                     # Target network update rate
    parser.add_argument("--policy_noise", default=0.02)              # Noise added to target policy during critic update
    parser.add_argument("--noise_clip", default=0.05)                # Range to clip target policy noise
    parser.add_argument("--policy_freq", default=2, type=int)       # Frequency of delayed policy updates
    # TD3 + BC
    parser.add_argument("--alpha", default=.0)
    parser.add_argument("--normalize", default=True)
    args = parser.parse_args()

    file_name = f"{args.policy}_{args.seed}"
    print("---------------------------------------")
    print(f"Policy: {args.policy}, Seed: {args.seed}")
    print("---------------------------------------")

    if not os.path.exists("./results"):
        os.makedirs("./results")

    if args.save_model and not os.path.exists("./models"):
        os.makedirs("./models")

    env = env_make()

    # Set seeds
    # env.seed(args.seed)
    env.action_space.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    state_dim = env.observation_space.shape[0]
    state_dim = 12
    action_dim = env.action_space.shape[0] 
    action_dim = 7
    # max_action = float(env.action_space.high[0])

    kwargs = {
        "state_dim": state_dim,
        "action_dim": action_dim,
        # "max_action": max_action,
        "discount": args.discount,
        "tau": args.tau,
        # TD3
        "policy_noise": args.policy_noise, # * max_action,
        "noise_clip": args.noise_clip, # * max_action,
        "policy_freq": args.policy_freq,
        # TD3 + BC
        "alpha": args.alpha
    }

    # Initialize policy
    policy = td3_bc.TD3_BC(**kwargs)

    if args.load_model != "":
        policy_file = file_name if args.load_model == "default" else args.load_model
        policy.load(f"./models/{policy_file}")

    
    replay_buffer = utils.ReplayBuffer(state_dim, action_dim)
    # replay_buffer.convert_D4RL(d4rl.qlearning_dataset(env))
    dataset = load_data(n=200)
    replay_buffer.convert_D4RL(dataset)
    if args.normalize:
        # state_mean,state_std = replay_buffer.normalize_states() 
        # action_mean,action_std = replay_buffer.normalize_actions() 
        s_scale, s_min = replay_buffer.normalize_states() 
        action_scale, action_min = replay_buffer.normalize_actions() 
    else:
        state_mean,state_std = 0,1
        action_mean,action_std = 0,1
    

    evaluations = []
    for t in range(int(args.max_timesteps)):
        policy.train(replay_buffer, args.batch_size)
        # Evaluate episode
        if (t + 1) % args.eval_freq == 0:
            print(f"Time steps: {t+1}")
            # _policy = lambda state : (action_std*policy.select_action((state[14:]-state_mean)/state_std) + action_mean).flatten()
            _policy = lambda state: (0.5*action_scale*(policy.select_action(torch.from_numpy(2*(state[14:]-s_min)/s_scale-1)) + 1)+action_min).flatten()
            R = eval_policy(_policy, args.seed+0, 0, 1)
            policy.writer.add_scalar('return', R, policy.epoch)
            evaluations.append(R)
            np.save(f"./results/{file_name}", evaluations)
            if args.save_model: policy.save(f"./models/{file_name}")

###############################################################################

if __name__ == '__main__':
    torch.manual_seed(0)
    np.random.seed(0)

    # Select an entry point; remaining arguments are passed to offline training.
    import sys
    mode = sys.argv.pop(1) if len(sys.argv) > 1 and sys.argv[1] in ("replay", "bc", "td3bc") else "td3bc"
    if mode == "replay":
        replay_demonstrations()
    elif mode == "bc":
        train_behavior_cloning()
    else:
        train_offline_policy()
