import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random, os, json, imageio
from collections import deque

ENV_NAME = "LunarLander-v3"
SEED = 42
GAMMA = 0.99
LR = 1e-3
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.995
MAX_EPISODES = 2000

MODEL_PATH = "./models/best_deep_sarsa.pt"
EVAL_PATH = "./evaluation/lunarlander_evaluation_results.json"
GIF_PATH = "./gifs/lunarlander.gif"
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
os.makedirs(os.path.dirname(EVAL_PATH), exist_ok=True)
os.makedirs(os.path.dirname(GIF_PATH), exist_ok=True)

class DeepSARSA(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.layer1 = nn.Linear(state_dim, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, action_dim)
        self.relu = nn.ReLU()  


    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.layer3(x)
        return x

def select_action(model, state, eps, n_actions):
    if random.random() < eps:
        return random.randrange(n_actions)
    with torch.no_grad():
        q = model(torch.FloatTensor(state))
        return torch.argmax(q).item()

def train():
    env = gym.make(ENV_NAME)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    q_net = DeepSARSA(state_dim, action_dim)
    optimizer = optim.Adam(q_net.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    eps = EPS_START
    best_reward = -float("inf")
    reward_history = []

    for ep in range(MAX_EPISODES):
        state, _ = env.reset(seed=SEED + ep)
        done = False
        total_reward = 0

        action = select_action(q_net, state, eps, action_dim)

        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

            next_action = select_action(q_net, next_state, eps, action_dim)

            q_values = q_net(torch.FloatTensor(state))
            q_value = q_values[action]

            with torch.no_grad():
                next_q = q_net(torch.FloatTensor(next_state))[next_action]
                target = reward + GAMMA * next_q * (1 - int(done))

            loss = loss_fn(q_value, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            state = next_state
            action = next_action

        eps = max(EPS_END, eps * EPS_DECAY)
        reward_history.append(total_reward)

        if ep % 10 == 0:
            avg_r = np.mean(reward_history[-10:])
            print(f"Episode {ep:4d} | eps={eps:.3f} | avgR={avg_r:.2f}")
            if avg_r > best_reward:
                best_reward = avg_r
                torch.save(q_net.state_dict(), MODEL_PATH)

    env.close()
    print("Training complete. Best avg reward:", best_reward)


def evaluate(n_episodes=100, record_gif=False):
    env = gym.make(ENV_NAME, render_mode="rgb_array" if record_gif else None)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    q_net = DeepSARSA(state_dim, action_dim)
    q_net.load_state_dict(torch.load(MODEL_PATH))
    q_net.eval()

    rewards = []
    frames = []

    for ep in range(n_episodes):
        state, _ = env.reset(seed=SEED + 100 + ep)
        done = False
        total_reward = 0
        while not done:
            if record_gif and ep == 0:
                frames.append(env.render())
            with torch.no_grad():
                q_values = q_net(torch.FloatTensor(state))
                action = torch.argmax(q_values).item()
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            state = next_state
        rewards.append(total_reward)

    mean_r = np.mean(rewards)
    std_r = np.std(rewards)

    with open(EVAL_PATH, "w") as f:
        json.dump({"mean_reward": float(mean_r), "std_reward": float(std_r)}, f, indent=2)

    print(f"Evaluation over {n_episodes} episodes → Mean={mean_r:.2f}, Std={std_r:.2f}")

    if record_gif:
        imageio.mimsave(GIF_PATH, frames, fps=30)
        print("Saved GIF to", GIF_PATH)

    env.close()

if __name__ == "__main__":
    train()
    evaluate(record_gif=True)
