# train_physics.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from config import Config
from dataset import HKDataset
import os

# --- 1. 定义世界模型 (World Model) ---
class WorldModel(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size = state_dim + action_dim, # 输入是 状态+动作
            hidden_size = Config.HIDDEN_DIM,
            num_layers = Config.LAYERS,
            batch_first = True
        )
        
        # 解码头：从隐藏层还原回状态
        self.head = nn.Sequential(
            nn.Linear(Config.HIDDEN_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, state_dim) # 预测下一个状态
        )
        
    def forward(self, state, action):
        # state: [Batch, Seq, S_Dim]
        # action: [Batch, Seq, A_Dim]
        
        # 拼接 State 和 Action
        x = torch.cat([state, action], dim=-1) # [Batch, Seq, S+A]
        
        # LSTM 推演
        lstm_out, _ = self.lstm(x) # [Batch, Seq, Hidden]
        
        # 预测每一步的输出
        pred_next_state = self.head(lstm_out) # [Batch, Seq, S_Dim]
        
        return pred_next_state

# --- 2. 训练流程 ---
def train():
    # 路径配置 (请修改为你存 jsonl 的文件夹)
    DATA_DIR = "./training_data"
    # 找到最新的一个 jsonl 文件
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.jsonl')]
    if not files:
        print("没有找到 .jsonl 数据！")
        return
    data_path = os.path.join(DATA_DIR, files[-1]) # 拿最新的一个试试
    
    # 准备数据
    dataset = HKDataset(data_path)
    loader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    
    # 初始化模型
    state_dim = len(Config.STATE_KEYS)
    action_dim = len(Config.ACTION_KEYS)
    
    model = WorldModel(state_dim, action_dim).to(Config.DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=Config.LR)
    criterion = nn.MSELoss() # 回归任务用均方误差
    
    print(f"Model created. State Dim: {state_dim}, Action Dim: {action_dim}")
    print("Start Training Physics Engine...")
    
    # 训练循环
    for epoch in range(Config.EPOCHS):
        model.train()
        total_loss = 0
        
        for batch_idx, (s, a, target) in enumerate(loader):
            s, a, target = s.to(Config.DEVICE), a.to(Config.DEVICE), target.to(Config.DEVICE)
            
            optimizer.zero_grad()
            
            # 前向传播：根据 (St, At) 预测 St+1
            pred = model(s, a)
            
            # 计算损失：预测值 vs 真实值
            loss = criterion(pred, target)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1}/{Config.EPOCHS} | MSE Loss: {avg_loss:.6f}")
        
        # 简单的过拟合检查：保存模型
        if (epoch+1) % 10 == 0:
            torch.save(model.state_dict(), "physics_model_test.pth")
            print("Model saved.")

if __name__ == "__main__":
    train()