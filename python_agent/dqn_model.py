import torch
import torch.nn as nn

class DuelingDQN(nn.Module):
    def __init__(self, input_dim, num_actions):
        """
        input_dim 是堆叠后的总大小。
        融入视觉和世界模型后，单帧 36 维 * 4 帧 = 144 维。
        """
        super(DuelingDQN, self).__init__()
        
        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU()
        )
        
        # Dueling 分支
        # 状态价值流 V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        # 动作优势流 A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_actions)
        )

    def forward(self, x):
        # 输入是 2D 张量: [batch_size, input_dim]
        x = x.view(x.size(0), -1)
        
        feat = self.feature_net(x)
        
        value = self.value_stream(feat)             # [batch, 1]
        advantage = self.advantage_stream(feat)     # [batch, num_actions]
        
        # Dueling 聚合公式: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        q = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q