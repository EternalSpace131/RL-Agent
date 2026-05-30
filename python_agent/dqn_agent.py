import random
import torch
import torch.nn as nn
import numpy as np
from collections import deque
from dqn_model import DuelingDQN 

class DuelingDQNAgent:
    def __init__(self, state_size, num_actions, frame_stack=4, lr=1e-4, gamma=0.99,
        epsilon=1.0, memory_size=100000, target_update=1000):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # input_dim = state_size * frame_stack
        self.model = DuelingDQN(state_size * frame_stack, num_actions).to(self.device)
        self.target_model = DuelingDQN(state_size * frame_stack, num_actions).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        
        self.frame_stack = frame_stack
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.memory = deque(maxlen=memory_size)
        self.state_buffer = deque(maxlen=frame_stack)
        self.gamma = gamma
        self.epsilon = epsilon
        self.num_actions = num_actions
        self.loss_fn = nn.SmoothL1Loss()
        self.target_update = target_update
        self.step_count = 0

    def reset_state_buffer(self, initial_state):
        """用初始状态填满缓冲区 (仅在碰到 Boss 的第一帧调用)"""
        self.state_buffer.clear()
        for _ in range(self.frame_stack):
            self.state_buffer.append(initial_state)

    def get_current_stacked_state(self):
        """仅仅返回当前堆叠状态的快照，绝对不修改 buffer (用于决策)"""
        return np.concatenate(list(self.state_buffer), axis=0)

    def step_state_buffer(self, next_state):
        """环境推进一步后，压入新状态，挤出老状态，并返回最新的堆叠特征 (用于存入经验池)"""
        self.state_buffer.append(next_state)
        return np.concatenate(list(self.state_buffer), axis=0)




    def select_action(self, stacked_state):
        """直接接收已经堆叠好的 1D numpy array 进行决策"""
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        
        # 转换为张量 [1, 144]
        state_tensor = torch.tensor(stacked_state, dtype=torch.float32).unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            q_values = self.model(state_tensor)
        self.model.train()
        return torch.argmax(q_values).item()

    def store(self, transition):
        self.memory.append(transition)

    def train_step(self, batch_size=32):
        if len(self.memory) < batch_size:
            return

        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(np.array(states), dtype=torch.float32).to(self.device)
        actions = torch.tensor(actions, dtype=torch.int64).unsqueeze(1).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(self.device)

        q_values = self.model(states).gather(1, actions)
        with torch.no_grad():
            max_next_q = self.target_model(next_states).max(1, keepdim=True)[0]
            target_q = rewards + (1 - dones) * self.gamma * max_next_q

        loss = self.loss_fn(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.step_count += 1
        if self.step_count % self.target_update == 0:
            self.target_model.load_state_dict(self.model.state_dict())

    def decay_epsilon(self, min_epsilon=0.05, decay_rate=0.995):
        self.epsilon = max(min_epsilon, self.epsilon * decay_rate)