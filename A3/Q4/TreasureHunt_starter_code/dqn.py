import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import matplotlib.pyplot as plt
import imageio
from PIL import Image

from env import TreasureHunt_v2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class QNetwork(nn.Module):
    def __init__(self, H=10, W=10):
        super(QNetwork, self).__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (H//4+1) * (W//4+1), 64), nn.ReLU(),
            nn.Linear(64, 4)
        )

    def forward(self, x):
        x = self.layers(x)
        return self.fc(x)


class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size=64):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (np.array(state), np.array(action), np.array(reward, dtype=np.float32),
                np.array(next_state), np.array(done, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)

class PrioritizedReplayBuffer:
    def __init__(self, capacity=100000, alpha=0.6, beta_start=0.4, beta_frames=30000):
        self.capacity = capacity
        self.buffer = []
        self.pos = 0
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1
        self.priorities = np.zeros((capacity,), dtype=np.float32)

    def push(self, state, action, reward, next_state, done):
        max_prio = self.priorities.max() if self.buffer else 1.0

        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.pos] = (state, action, reward, next_state, done)

        self.priorities[self.pos] = max_prio
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size=64):
        if len(self.buffer) == self.capacity:
            prios = self.priorities
        else:
            prios = self.priorities[:self.pos]

        probs = prios ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(len(self.buffer), batch_size, p=probs)

        samples = [self.buffer[idx] for idx in indices]
        states, actions, rewards, next_states, dones = zip(*samples)

        total = len(self.buffer)
        beta = self.beta_start + (1 - self.beta_start) * (self.frame / self.beta_frames)
        beta = min(1.0, beta)
        self.frame += 1

        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
            indices,
            torch.tensor(weights, dtype=torch.float32).to(device),
        )

    def update_priorities(self, indices, priorities):
        self.priorities[indices] = priorities

    def __len__(self):
        return len(self.buffer)



def epsilon_decay(epsilon, eps_end, decay_factor):
    return max(epsilon * decay_factor, eps_end)


def save_gif(env, policy_func, filename="policy.gif", max_steps=80):
    frames = []
    
    state = env.reset()  
    
    for _ in range(max_steps):
        frame_img = env.render(state, return_image=True)
        frames.append(Image.fromarray(frame_img.astype("uint8")))
        action = policy_func(state)
        state, reward = env.step(action)
    imageio.mimsave(filename, frames, duration=1.0)


def train_dqn():
    EPISODES = 30000  
    BATCH_SIZE = 64
    GAMMA = 0.99
    LR = 1e-4
    TARGET_UPDATE_FREQ = 100
    EPS_START = 1.0
    EPS_END = 0.1
    DECAY_FACTOR = 0.9997

    env = TreasureHunt_v2()
    state = env.reset()

    q_net = QNetwork().to(device)
    target_net = QNetwork().to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=LR)
    buffer = ReplayBuffer()
    # buffer = PrioritizedReplayBuffer()

    epsilon = EPS_START
    rewards_history = []
    best_mean_reward = -99999

    os.makedirs("models", exist_ok=True)
    os.makedirs("plots", exist_ok=True)
    os.makedirs("gifs", exist_ok=True)

    for ep in range(EPISODES):
        state = env.reset()
        total_reward = 0

        for step in range(100):
            s = torch.FloatTensor(state).unsqueeze(0).to(device)

            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                with torch.no_grad():
                    action = q_net(s).argmax().item()

            next_state, reward = env.step(action)

            done = False
            buffer.push(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

            if len(buffer) >= BATCH_SIZE:
                batch = buffer.sample(BATCH_SIZE)
                bs, ba, br, bns, bd = batch
                # bs, ba, br, bns, bd, idxs, weights = batch

                bs = torch.FloatTensor(bs).to(device)
                ba = torch.LongTensor(ba).unsqueeze(1).to(device)
                br = torch.FloatTensor(br).to(device)
                bns = torch.FloatTensor(bns).to(device)
                bd = torch.FloatTensor(bd).to(device)

                q_values = q_net(bs).gather(1, ba).squeeze()
                with torch.no_grad():
                    next_q = target_net(bns).max(1)[0]
                target = br + GAMMA * next_q * (1 - bd)

                # td_error = q_values - target
                # loss = (weights*td_error.pow(2)).mean()

                loss = F.mse_loss(q_values, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # buffer.update_priorities(idxs, td_error.abs().cpu().detach().numpy() + 1e-5)


        epsilon = epsilon_decay(epsilon, EPS_END, DECAY_FACTOR)
        rewards_history.append(total_reward)

        if ep % TARGET_UPDATE_FREQ == 0:
            target_net.load_state_dict(q_net.state_dict())

        if ep % 100 == 0 and ep > 1000:
            mean_last_500 = np.mean(rewards_history[-500:])
            # print(f"Episode {ep}, AvgReward={mean_last_500:.3f}, eps={epsilon:.3f}")
            print("Episode {0}, AvgReward={1:.3f}, eps={2:.3f}".format(ep, mean_last_500, epsilon))
            if mean_last_500 > best_mean_reward:
                best_mean_reward = mean_last_500
                torch.save(q_net.state_dict(), "./models/best_treasure_dqn_run3.pt")


    plt.plot(rewards_history)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Training Rewards - TreasureHunt-v2")
    plt.savefig("plots/treasure_reward_run3.png")

    best_policy = lambda s: q_net(torch.FloatTensor(s).unsqueeze(0).to(device)).argmax().item()
    rand_policy = lambda s: random.randint(0, 3)

    env.visualize_policy_execution(best_policy, path = 'gifs/trained_treasurehunt_run3.gif')
    env.visualize_policy_execution(rand_policy, path = 'gifs/random_treasurehunt_run3.gif')

    save_gif(env, best_policy, "gifs/trained_treasurehunt_run3.gif")
    save_gif(env, rand_policy, "gifs/random_treasurehunt_run3.gif")



if __name__ == "__main__":
    # train_dqn()
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env=TreasureHunt_v2()
    env.reset()
    # model = QNetwork()  # Initialize model architecture
    # model.load_state_dict(torch.load("./models/best_treasure_dqn_run3.pt", map_location=device))
    # model.to(device)
    # model.eval()  

    # best_policy = lambda s: model(torch.FloatTensor(s).unsqueeze(0).to(device)).argmax().item()
    rand_policy = lambda s: random.randint(0, 3)
    env.visualize_policy_execution(rand_policy, path = 'gifs/random_treasurehunt_run3.gif')
    # save_gif(env, best_policy, "gifs/trained_treasurehunt_run3.gif")
    # save_gif(env, best_policy, "gifs/trained_treasurehunt_run3.gif")