import stat
import math
from sklearn.model_selection import learning_curve
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import os
from collections import deque
import copy

from cliff import MultiGoalCliffWalkingEnv

# Hyperparameters
NUM_SEEDS = 1
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE = torch.device("cpu")
BATCH_SIZE = 64


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def state_to_tensor(state, env):
    """Converts the environment's discrete state into a feature tensor."""
    grid_size = env.height * env.width
    position_index = state >> 2
    checkpoint_status = state & 0b11
    # print(position_index,checkpoint_status)
    # checkpoint_status = state // grid_size
    # position_index = state % grid_size
    
    y = position_index // env.width
    x = position_index % env.width

    checkpoints_binary = [(checkpoint_status >> i) & 1 for i in range(2)]
    
    features = [y / env.height, x / env.width] + checkpoints_binary
    return torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(DEVICE)

class LinearDQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearDQN, self).__init__()
        # TODO: Implement linear network

        self.layer = nn.Linear(input_dim,output_dim)
        pass
    
    def forward(self, x):
        # TODO: Implement forward pass
        return self.layer(x)
        pass

class NonLinearDQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(NonLinearDQN, self).__init__()
        # TODO: Implement non-linear network with hidden layers
        self.layer1 = nn.Linear(input_dim,input_dim)
        self.layer2 = nn.Linear(input_dim,input_dim)
        self.layer3 = nn.Linear(input_dim,output_dim)
        self.layer4 = nn.Linear(output_dim,output_dim)
        self.relu = nn.ReLU()
        pass
    
    def forward(self, x):
        # TODO: Implement forward pass

        x=self.relu(self.layer1(x))
        x=self.relu(self.layer2(x))
        x=self.relu(self.layer3(x))
        x=self.layer4(x)
        return x
        pass


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buffer.append((s, a, r, s2, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, done = zip(*batch)
        s = torch.cat(s)  
        a = torch.tensor(a, dtype=torch.long, device=DEVICE).unsqueeze(1)
        r = torch.tensor(r, dtype=torch.float32, device=DEVICE).unsqueeze(1)
        s2 = torch.cat(s2)
        done = torch.tensor(done, dtype=torch.float32, device=DEVICE).unsqueeze(1)
        return s, a, r, s2, done

    def __len__(self):
        return len(self.buffer)

class DQNTrainer:
    def __init__(self, env, network, optimizer, seed=0, replay_buffer_capacity=10000):
        self.env = env
        self.net = network
        self.optimizer = optimizer
        self.seed = seed

        self.global_step = 0
        self.gamma = 0.99
        self.epsilon_start = 1.0
        self.epsilon = 1.0
        self.epsilon_end = 0.1
        self.epsilon_decay_steps = 500000

        self.policy_net = self.net
        self.target_net = copy.deepcopy(self.policy_net)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.replay_buffer = ReplayBuffer(replay_buffer_capacity)
        
        # TODO: Initialize target network, replay buffer, epsilon, etc.
        pass
    
    def prefill_replay_buffer(self, min_replay_size=1000, max_steps=2000):
        print(f"Prefilling Replay Buffer until {min_replay_size} transitions ...")
        steps = 0
        index, _ = self.env.reset()
        state = state_to_tensor(index, self.env)

        while len(self.replay_buffer) < min_replay_size and steps < max_steps:
            action = random.randrange(self.env.action_space.n)
            next_index, reward, terminated, truncated, _ = self.env.step(action)
            next_state = state_to_tensor(next_index, self.env)

            self.replay_buffer.push(state, action, reward, next_state, terminated or truncated)

            steps += 1
            if terminated or truncated:
                index, _ = self.env.reset()
                state = state_to_tensor(index, self.env)
            else:
                state = next_state



        

    def calculate_epsilon(self):
        # eps = max(self.epsilon_end,
        #           self.epsilon_start - (self.epsilon_start - self.epsilon_end) * (self.global_step / float(self.epsilon_decay_steps)))
        eps = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * math.exp(-1.0 * self.global_step / self.epsilon_decay_steps)
        return eps
        
        # self.epsilon = max(self.epsilon_end, self.epsilon * 0.99995)
        # return self.epsilon

    def select_action(self, state_tensor, greedy = False):

        # TODO: Implement action selection
        if not greedy and (random.random() < self.calculate_epsilon()):
            action = random.randrange(self.env.action_space.n)
            # print(action)
            return action
        else:
            with torch.no_grad():
                qvals = self.policy_net(state_tensor)
                return int(torch.argmax(qvals, dim=1).item())
        pass
    
    def optimize_model(self):
        # TODO: Implement DQN loss computation and backpropagation
        if len(self.replay_buffer) < BATCH_SIZE:
            return None

        s, a, r, s2, done = self.replay_buffer.sample(BATCH_SIZE)
        q_values = self.policy_net(s).gather(1, a) 

        with torch.no_grad():
            next_q = self.target_net(s2).max(1)[0].unsqueeze(1)
            target = r + self.gamma * next_q * (1.0 - done)

        loss = F.mse_loss(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        # nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.optimizer.step()

        return loss.item()
        pass
    
    def train(self, num_episodes):
        # TODO: Implement training loop with experience collection
        # Return average reward
        self.prefill_replay_buffer()
        episode_rewards = []
        batch_losses = []
        num_steps = 0
        max_steps = 1000
        periodic_update = 100
        for ep in range(num_episodes):
            index, _ = self.env.reset()
            state = state_to_tensor(index, self.env)
            total_reward = 0
            for t in range(max_steps):
                action = self.select_action(state)
                next_index, reward, terminated, truncated, _ = self.env.step(action)
                next_state = state_to_tensor(next_index, self.env)
                num_steps += 1
                self.global_step += 1
                total_reward += reward
                done = terminated or truncated

                self.replay_buffer.push(state, action, reward, next_state, done)
                
                
                min_replay_size = 1000

                if len(self.replay_buffer) > min_replay_size:
                    loss = self.optimize_model()
                    if loss is not None:
                        batch_losses.append(loss)
                    if self.global_step % periodic_update == 0:
                        # self.target_net.load_state_dict(self.policy_net.state_dict())
                        tau = 0.01  # try 0.005 if training is slow
                        for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
                            target_param.data.copy_(tau * policy_param.data + (1.0 - tau) * target_param.data)

                if done:
                    # print("Episode {} finished after {} timesteps at position {}".format(ep+1, t+1, (self.env.agent_pos[0]+1,self.env.agent_pos[1]+1)))
                    break

                state = next_state
                
            episode_rewards.append(total_reward)
            if (ep + 1) % 10 == 0 or ep == 0:
                # mean_recent = np.mean(episode_rewards[-25:])
                print(f"Seed {self.seed}, Episode {ep+1}/{num_episodes}, recent avg reward {episode_rewards[-1]:.2f}, epsilon {self.calculate_epsilon():.3f}")
        # print(episode_rewards)
        return episode_rewards, batch_losses
        pass
    
    def evaluate(self, num_episodes=100):
        rewards = []
        max_steps = 1000
        for ep in range(num_episodes):
            obs, _ = self.env.reset()
            state = state_to_tensor(obs, self.env)
            total_reward = 0.0
            for t in range(max_steps):
                action = self.select_action(state, greedy=True)
                next_obs, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                state = state_to_tensor(next_obs, self.env)
                if terminated or truncated:
                    break
            rewards.append(total_reward)
        return rewards
        # TODO: Implement evaluation without exploration
        # Return mean and std of evaluation rewards
        pass



def main():
    input_dim = 4  # State representation dimension
    
    # Training environments
    train_env = MultiGoalCliffWalkingEnv(train=True)
    eval_env = MultiGoalCliffWalkingEnv(train=False)
    
    output_dim = train_env.action_space.n

    learning_rate = 0.001
    NUM_EPISODES_TRAIN = 100000
    linear_all_seed_rewards=[]
    # Train Linear Agent
    print(f"Training Linear Agent on Device : {DEVICE}")

    for seed in range(NUM_SEEDS):
        print(f"--- Linear Seed {seed+1}/{NUM_SEEDS} ---")
        set_seed(seed+1)
        train_env = MultiGoalCliffWalkingEnv(train=True)
        eval_env = MultiGoalCliffWalkingEnv(train=False)
        
        non_linear_model = NonLinearDQN(input_dim, output_dim).to(DEVICE)
        optimizer = optim.Adam(non_linear_model.parameters(), lr=learning_rate)
        
        trainer = DQNTrainer(train_env, non_linear_model, optimizer, seed=seed)
        train_rewards, _ = trainer.train(num_episodes=NUM_EPISODES_TRAIN)
        linear_all_seed_rewards.append(train_rewards)
        print(f"Linear Seed {seed+1} training completed.")
        # print(linear_all_seed_rewards)
        
        # # Evaluate this seed's model to find the best one
        # print("Evaluating trained model for this seed...")
        # eval_rewards = trainer.evaluate(num_episodes=EVAL_EPISODES)
        # current_mean_eval = np.mean(eval_rewards)
        
        # if current_mean_eval > best_linear_eval_reward:
        #     best_linear_eval_reward = current_mean_eval
        #     # Save the model's state dictionary
        #     best_linear_model_state = copy.deepcopy(linear_model.state_dict())
        #     print(f"New best linear model found! Eval reward: {current_mean_eval:.2f}")

        # train_env.close()
        # eval_env.close()

    # Save the best linear model
    # if best_linear_model_state:
    #     torch.save(best_linear_model_state, "Q1/models/best_linear.pt")
    #     print("Best linear model saved to Q1/models/best_linear.pt")
    # TODO: Implement multi-seed training for linear agent
    # Save best model 
    
    # Train Non-Linear Agent  
    print("Training Non-Linear Agent...")
    # TODO: Implement multi-seed training for non-linear agent
    # Save best model
    
    # Evaluation
    print("Evaluation...")
    # TODO: Load best models and evaluate on eval_env
    # Report mean and std for 100 evaluation episodes
    
    # TODO: Create training reward plots

if __name__ == '__main__':
    main()
