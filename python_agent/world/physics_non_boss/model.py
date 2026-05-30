import torch
import torch.nn as nn

class BossWorldModel(nn.Module):
    def __init__(self, input_dim=13, hidden_dim=64, num_layers=2, num_classes=8):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)       # out: [B, seq_len, hidden_dim]
        out = self.fc(out[:, -1, :]) # 取序列最后一步预测下一个状态
        return out
