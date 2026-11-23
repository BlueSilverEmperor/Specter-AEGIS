import torch
import torch.nn as nn
import torch.nn.functional as F
import collections
import random
import numpy as np

# GPU Acceleration - Auto-detection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SpectrumCNN(nn.Module):
    def __init__(self):
        super(SpectrumCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # Robust Sensing: Add Spatial Dropout to handle low SNR / harsh fading
        self.dropout = nn.Dropout2d(p=0.2)
        self.adap_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(8 * 4 * 4, 2)
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.dropout(x)
        x = self.adap_pool(x)
        x = torch.flatten(x, 1)
        return self.fc1(x)

class DuelingDQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DuelingDQN, self).__init__()
        # Predictive Awareness: LSTM processes the temporal sequence of spectrum states
        self.lstm = nn.LSTM(input_size=state_dim, hidden_size=64, batch_first=True)
        self.val_fc = nn.Linear(64, 32)
        self.val_out = nn.Linear(32, 1)
        self.adv_fc = nn.Linear(64, 32)
        self.adv_out = nn.Linear(32, action_dim)
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, state_dim)
        lstm_out, _ = self.lstm(x)
        
        # Take the output of the final time step in the sequence
        final_step = lstm_out[:, -1, :]
        
        val = self.val_out(F.relu(self.val_fc(final_step)))
        adv = self.adv_out(F.relu(self.adv_fc(final_step)))
        return val + adv - adv.mean(dim=1, keepdim=True)

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = collections.deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)
    def __len__(self): return len(self.buffer)

class AgentD3QN:
    def __init__(self, state_dim, action_dim):
        self.action_dim = action_dim
        self.model = DuelingDQN(state_dim, action_dim).to(DEVICE)
        self.target_model = DuelingDQN(state_dim, action_dim).to(DEVICE)
        self.target_model.load_state_dict(self.model.state_dict())
        self.gpu_active = torch.cuda.is_available()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.memory = ReplayBuffer(10000)
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.999
        self.latest_loss = 0.0
        self.train_steps = 0
        
    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            return self.model(state_tensor).argmax().item()
            
    def compute_polite_reward(self, is_occupied):
        return -100.0 if is_occupied else 10.0

    def step(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)
        if len(self.memory) > 64:
            self.train_batch(64)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def train_batch(self, batch_size):
        states, actions, rewards, next_states, dones = self.memory.sample(batch_size)
        s_t = torch.tensor(states, dtype=torch.float32).to(DEVICE)
        a_t = torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(DEVICE)
        r_t = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        ns_t = torch.tensor(next_states, dtype=torch.float32).to(DEVICE)
        d_t = torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        
        with torch.no_grad():
            next_actions = self.model(ns_t).argmax(1, keepdim=True)
            next_targets = self.target_model(ns_t).gather(1, next_actions)
            targets = r_t + (self.gamma * next_targets * (1 - d_t))
            
        expected = self.model(s_t).gather(1, a_t)
        loss = F.mse_loss(expected, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.latest_loss = loss.item()
        self.train_steps += 1
        if self.train_steps % 5 == 0:
            for tgt, src in zip(self.target_model.parameters(), self.model.parameters()):
                tgt.data.copy_(0.02 * src.data + 0.98 * tgt.data)
