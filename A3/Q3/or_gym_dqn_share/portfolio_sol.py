import os
import time
import math
import random
import itertools
from collections import deque, namedtuple

import numpy as np
import matplotlib
matplotlib.use('Agg')  # change to 'tkagg' if you want interactive windows
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from or_gym.envs.finance.discrete_portfolio_opt import DiscretePortfolioOptEnv

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

DEVICE = "cuda"  

MODE = "sum_all"           # "final" or "sum_all"
NUM_EPISODES = 20000      
MAX_STEPS_PER_EP = 10    
BATCH_SIZE = 64
BUFFER_CAPACITY = 10000
GAMMA = 0.99
LR = 1e-4
TARGET_UPDATE_EP = 50   
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 50000.0      
MIN_REPLAY_SIZE = 2000   
REWARD_SCALING = 1.0    
SAVE_DIR = "q3_outputs_part2"
os.makedirs(SAVE_DIR, exist_ok=True)

Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'done'))

class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)
    def push(self, *args):
        self.memory.append(Transition(*args))
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    def __len__(self):
        return len(self.memory)

class QNetwork(nn.Module):
    def __init__(self, n_observations, n_actions):
        super(QNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(n_observations, 128),
            nn.ReLU(),
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )
    def forward(self, x):
        return self.net(x)


def build_action_map(env):
    low = np.array(env.action_space.low, dtype=int)
    high = np.array(env.action_space.high, dtype=int)
    choices_per_asset = [list(range(int(l), int(h) + 1)) for l,h in zip(low, high)]
    grid = list(itertools.product(*choices_per_asset))
    return np.array(grid, dtype=np.int32)


def compute_wealth_from_obs(obs, num_assets):
    obs = np.array(obs, dtype=float)
    cash = obs[0]
    prices = obs[1:1+num_assets]
    holdings = obs[1+num_assets:1+2*num_assets]
    return float(cash + np.dot(prices, holdings))

def select_action_eps(policy_net, state, action_map, eps):
    if random.random() < eps:
        idx = random.randrange(action_map.shape[0])
        return action_map[idx].copy(), idx
    else:
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            q = policy_net(s)
            idx = int(torch.argmax(q, dim=1).item())
            return action_map[idx].copy(), idx

def optimize_model(policy_net, target_net, optimizer, memory, batch_size, gamma):
    if len(memory) < batch_size:
        return None
    batch = memory.sample(batch_size)
    trans = Transition(*zip(*batch))


    states = torch.tensor(np.stack(trans.state), dtype=torch.float32).to(DEVICE)
    actions = torch.tensor(trans.action, dtype=torch.long).unsqueeze(1).to(DEVICE)
    rewards = torch.tensor(trans.reward, dtype=torch.float32).unsqueeze(1).to(DEVICE)
    next_states = torch.tensor(np.stack(trans.next_state), dtype=torch.float32).to(DEVICE)
    dones = torch.tensor(trans.done, dtype=torch.float32).unsqueeze(1).to(DEVICE)


    q_vals = policy_net(states).gather(1, actions)
    with torch.no_grad():
        next_q = target_net(next_states).max(1)[0].unsqueeze(1)
        target_q = rewards + (1.0 - dones) * gamma * next_q

    loss = F.mse_loss(q_vals, target_q)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())


def train(env,mode="final",
          num_episodes=NUM_EPISODES,
          max_steps=MAX_STEPS_PER_EP,
          batch_size=BATCH_SIZE,
          buffer_capacity=BUFFER_CAPACITY,
          gamma=GAMMA,
          lr=LR,
          target_update_ep=TARGET_UPDATE_EP,
          eps_start=EPS_START,
          eps_end=EPS_END,
          eps_decay=EPS_DECAY,
          reward_scaling=REWARD_SCALING,
          min_replay_size=MIN_REPLAY_SIZE):
    obs = env.reset()
    obs_dim = env.observation_space.shape[0]
    num_assets = 5
    action_map = build_action_map(env)
    n_actions = action_map.shape[0]
    print(f"obs_dim={obs_dim}, num_assets={num_assets}, n_actions={n_actions}")

    policy_net = QNetwork(obs_dim, n_actions).to(DEVICE)
    target_net = QNetwork(obs_dim, n_actions).to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()
    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    memory = ReplayMemory(buffer_capacity)

    losses = []
    loss_steps = []
    episode_returns = []
    total_steps = 0

    s = env.reset()
    for _ in range(min_replay_size):
        a_idx = random.randrange(n_actions)
        a_vec = action_map[a_idx]
        ns, env_reward, done, _ = env.step(a_vec)
        
        if mode == "final":
            w_s = compute_wealth_from_obs(s, num_assets)
            w_ns = compute_wealth_from_obs(ns, num_assets)
            shaping = gamma * w_ns - w_s
            r = (env_reward if env_reward != 0 else 0.0) + shaping
        else: 
            w_ns = compute_wealth_from_obs(ns, num_assets)
            r = w_ns
        r *= reward_scaling
        memory.push(np.array(s, dtype=np.float32), int(a_idx), np.array(ns, dtype=np.float32), float(r), bool(done))
        s = ns
        if done:
            s = env.reset()

    print("Initial replay filled:", len(memory))

    for ep in range(1, num_episodes + 1):
        state = env.reset()
        ep_return = 0.0
        for t in range(max_steps):
            eps = eps_end + (eps_start - eps_end) * math.exp(-1.0 * total_steps / eps_decay)
            a_vec, a_idx = select_action_eps(policy_net, state, action_map, eps)
            next_state, env_reward, done, _ = env.step(a_vec)

            if mode == "final":
                w_s = compute_wealth_from_obs(state, num_assets)
                w_ns = compute_wealth_from_obs(next_state, num_assets)
                shaping = gamma * w_ns - w_s
                r = (env_reward if env_reward != 0 else 0.0) + shaping
            else:  
                r = compute_wealth_from_obs(next_state, num_assets)

            r *= reward_scaling

            memory.push(np.array(state, dtype=np.float32), int(a_idx), np.array(next_state, dtype=np.float32), float(r), bool(done))
            loss = optimize_model(policy_net, target_net, optimizer, memory, batch_size, gamma)
            if loss is not None:
                losses.append(loss)
                loss_steps.append(total_steps)

            state = next_state
            ep_return = compute_wealth_from_obs(next_state, num_assets)
            total_steps += 1

            if done:
                break

        episode_returns.append(ep_return)


        if ep % target_update_ep == 0:
            target_net.load_state_dict(policy_net.state_dict())

        if ep % 50 == 0 or ep == 1:
            recent = np.mean(episode_returns[-50:]) if len(episode_returns) >= 1 else 0.0
            print(f"Ep {ep}/{num_episodes} | recent_return(avg50)={recent:.4f} | eps={eps:.3f} | replay={len(memory)} | total_steps={total_steps}")


    model_path = os.path.join(SAVE_DIR, f"dqn_{mode}_model.pt")
    torch.save(policy_net.state_dict(), model_path)
    print("Saved model to", model_path)

    np.save(os.path.join(SAVE_DIR, f"losses_{mode}.npy"), np.array(losses, dtype=float))

    return policy_net, action_map, losses, loss_steps, episode_returns, num_assets

def evaluate_on_seeds(policy_net, action_map, num_assets, n_seeds=100, mode=MODE):
    policy_net.eval()
    T = 10 
    wealth_matrix = np.zeros((n_seeds, T)) 
    final_wealths = np.zeros(n_seeds)

    base_seed = 1000
    for i in range(n_seeds):
        s = base_seed + i
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        env = DiscretePortfolioOptEnv()
        env.seed(int(s))
        state = env.reset()
        for t in range(T):
            with torch.no_grad():
                s_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                q = policy_net(s_t)
                idx = int(torch.argmax(q, dim=1).cpu().numpy()[0])
            action = action_map[idx].copy()
            next_state, reward, done, _ = env.step(action)
            w = compute_wealth_from_obs(next_state, num_assets)
            wealth_matrix[i, t] = w
            state = next_state
            if done:
                if t < T - 1:
                    wealth_matrix[i, t+1:] = w
                break
        final_wealths[i] = wealth_matrix[i, -1]

    mean_per_t = wealth_matrix.mean(axis=0)
    std_per_t = wealth_matrix.std(axis=0)
    mean_final = float(final_wealths.mean())
    std_final = float(final_wealths.std())
    overall_mean = float(wealth_matrix.mean())
    overall_std = float(wealth_matrix.std())

    return wealth_matrix, mean_per_t, std_per_t, mean_final, std_final, overall_mean, overall_std

def plot_mean_std(mean_t, std_t, mode):
    ts = np.arange(1, len(mean_t) + 1)
    plt.figure(figsize=(8,5))
    plt.plot(ts, mean_t, label='mean wealth')
    plt.fill_between(ts, mean_t - std_t, mean_t + std_t, alpha=0.25, label='±1 std')
    plt.xlabel('Step (1..10)')
    plt.ylabel('Wealth')
    plt.title(f'Mean ± Std Wealth across seeds ({mode})')
    plt.legend()
    plt.grid(True)
    out = os.path.join(SAVE_DIR, f"wealth_mean_std_{mode}.png")
    plt.savefig(out)
    plt.close()
    print("Saved plot:", out)

def plot_loss_curve(losses, loss_steps, mode):
    if len(losses) == 0:
        print("No losses to plot.")
        return
    plt.figure(figsize=(8,5))
    plt.plot(loss_steps, losses, linewidth=0.8)
    plt.xlabel("Optimization step")
    plt.ylabel("MSE loss")
    plt.title(f"Loss curve ({mode})")
    plt.grid(True)
    out = os.path.join(SAVE_DIR, f"loss_curve_{mode}.png")
    plt.savefig(out)
    plt.close()
    print("Saved loss plot:", out)


def main():
    print("Mode:", MODE)
    env = DiscretePortfolioOptEnv()
    env.reset()

    print("Training started ...")
    start = time.time()
    policy_net, action_map, losses, loss_steps, episode_returns, num_assets = train(
        env,
        mode=MODE,
        num_episodes=NUM_EPISODES,
        max_steps=MAX_STEPS_PER_EP,
        batch_size=BATCH_SIZE,
        buffer_capacity=BUFFER_CAPACITY,
        gamma=GAMMA,
        lr=LR,
        target_update_ep=TARGET_UPDATE_EP,
        eps_start=EPS_START,
        eps_end=EPS_END,
        eps_decay=EPS_DECAY,
        reward_scaling=REWARD_SCALING,
        min_replay_size=MIN_REPLAY_SIZE
    )
    elapsed = time.time() - start
    print(f"Training finished in {elapsed/60.0:.2f} minutes")


    n_seeds = 100
    print(f"Evaluating greedy policy on {n_seeds} seeds ...")
    wealth_matrix, mean_per_t, std_per_t, mean_final, std_final, overall_mean, overall_std = evaluate_on_seeds(
        policy_net, action_map, num_assets, n_seeds=n_seeds, mode=MODE
    )

    print("Mean wealth per timestep (1..10):", mean_per_t)
    print("Std  wealth per timestep (1..10):", std_per_t)
    print(f"Mean final wealth (t=10): {mean_final:.4f}, std final wealth: {std_final:.4f}")
    if MODE == "final":
        ratio_final = mean_final / std_final if std_final > 0 else float('inf')
        print(f"Ratio mean/std at final timestep: {ratio_final:.4f}")
    else:
        ratio_overall = overall_mean / overall_std if overall_std > 0 else float('inf')
        print(f"Ratio mean/std over all timesteps & seeds: {ratio_overall:.4f}")

    np.save(os.path.join(SAVE_DIR, f"wealth_matrix_{MODE}.npy"), wealth_matrix)
    np.save(os.path.join(SAVE_DIR, f"mean_per_t_{MODE}.npy"), mean_per_t)
    np.save(os.path.join(SAVE_DIR, f"std_per_t_{MODE}.npy"), std_per_t)

    plot_mean_std(mean_per_t, std_per_t, MODE)
    plot_loss_curve(losses, loss_steps, MODE)

    if len(losses) > 0:
        print(f"Loss: last={losses[-1]:.6f}, mean={np.mean(losses):.6f}")
    print("Done. Outputs stored in", SAVE_DIR)

if __name__ == "__main__":
    main()




