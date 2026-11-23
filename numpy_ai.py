import numpy as np
import collections
import random

class NumpyDQN:
    """ A simple Numpy-based Q-Learning agent to 'train' without Torch. """
    def __init__(self, action_dim):
        self.action_dim = action_dim
        self.q_table = collections.defaultdict(lambda: np.zeros(action_dim))
        self.lr = 0.1
        self.gamma = 0.95
        self.epsilon = 0.1
        self.train_steps = 0
        self.latest_loss = 0.0

    def select_action(self, state):
        state_key = tuple(np.array(state).flatten())
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        return np.argmax(self.q_table[state_key])

    def step(self, state, action, reward, next_state, done):
        state_key = tuple(np.array(state).flatten())
        next_state_key = tuple(np.array(next_state).flatten())
        
        # Q-Learning update
        best_next_action = np.argmax(self.q_table[next_state_key])
        td_target = reward + self.gamma * self.q_table[next_state_key][best_next_action]
        td_error = td_target - self.q_table[state_key][action]
        self.q_table[state_key][action] += self.lr * td_error
        
        self.latest_loss = abs(td_error)
        self.train_steps += 1
        self.epsilon = max(0.01, self.epsilon * 0.999)

    def compute_polite_reward(self, is_occupied):
        return -100.0 if is_occupied else 10.0
