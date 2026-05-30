# visualize.py
import torch
import matplotlib.pyplot as plt
import numpy as np
from config import Config
from dataset import HKDataset
from train_physics import WorldModel
import os

def visualize():
    # 加载模型
    model = WorldModel(len(Config.STATE_KEYS), len(Config.ACTION_KEYS)).to("cpu")
    if os.path.exists("physics_model_test.pth"):
        model.load_state_dict(torch.load("physics_model_test.pth"))
        print("模型加载成功！")
    else:
        print("找不到模型文件！")
        return

    model.eval()

    # 加载数据
    data_files = [f for f in os.listdir("./training_data") if f.endswith('.jsonl')]
    dataset = HKDataset(os.path.join("./training_data", data_files[-1]))
    
    # 测试
    start_idx = np.random.randint(0, len(dataset) - 100)
    
    # 准备数据
    real_states = dataset.states[start_idx : start_idx + 100] # [100, S_dim]
    actions = dataset.actions[start_idx : start_idx + 100]    # [100, A_dim]
    
    # 开始做梦 
    pred_states = []
    
    # 先给模型喂前 16 帧真实数据，让 LSTM 的隐藏层(Memory) 初始化
    warmup_len = 16
    test_len = 60 # 之后让模型自己推演 60 帧 (约 3秒)
    
    # 初始化 hidden state
    h, c = None, None
    
    # 记录当前状态
    current_state = real_states[0].unsqueeze(0) # [1, S_dim]
    
    with torch.no_grad():
        for t in range(warmup_len + test_len):
            # 获取当前动作 
            current_action = actions[t].unsqueeze(0) # [1, A_dim]
            
            # 拼接
            x = torch.cat([current_state, current_action], dim=-1).unsqueeze(1) # [1, 1, S+A]
            
            # LSTM 前向
            if t == 0:
                out, (h, c) = model.lstm(x)
            else:
                out, (h, c) = model.lstm(x, (h, c))
            
            next_state_pred = model.head(out[:, -1, :]) # [1, S_dim]
            
            pred_states.append(next_state_pred.squeeze().numpy())
            
            if t < warmup_len:
                current_state = real_states[t+1].unsqueeze(0)
            else:
                current_state = next_state_pred
    
    pred_states = np.array(pred_states)
    
    plt.figure(figsize=(12, 6))
    
    # X 轴轨迹
    plt.subplot(1, 2, 1)
    plt.plot(real_states[:warmup_len+test_len, 0], label='Real X', color='black', linewidth=2)
    plt.plot(pred_states[:, 0], label='Predicted X', color='cyan', linestyle='--')
    plt.axvline(x=warmup_len, color='r', linestyle=':', label='Start Dreaming')
    plt.title("Player X Position (Normalized)")
    plt.legend()
    
    # Y 轴轨迹
    plt.subplot(1, 2, 2)
    plt.plot(real_states[:warmup_len+test_len, 1], label='Real Y', color='black', linewidth=2)
    plt.plot(pred_states[:, 1], label='Predicted Y', color='orange', linestyle='--')
    plt.axvline(x=warmup_len, color='r', linestyle=':', label='Start Dreaming')
    plt.title("Player Y Position (Normalized)")
    plt.legend()
    
    plt.show()

if __name__ == "__main__":
    visualize()