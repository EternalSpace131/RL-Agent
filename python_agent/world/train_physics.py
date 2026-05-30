import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
from config import Config
from dataset import HKDataset

# --- World Model ---
class WorldModel(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=state_dim + action_dim,
            hidden_size=Config.HIDDEN_DIM,
            num_layers=Config.LAYERS,
            batch_first=True
        )
        self.head = nn.Sequential(
            nn.Linear(Config.HIDDEN_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, state_dim)
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        lstm_out, _ = self.lstm(x)
        pred_next_state = self.head(lstm_out)
        return pred_next_state

# --- Plotting ---
def plot_preview(model, dataset, epoch, save_dir):
    model.eval()
    for _ in range(20):
        idx = np.random.randint(0, len(dataset))
        seq_id, start = dataset.valid_indices[idx]
        s_data, _, _ = dataset.flat_data[seq_id]
        segment = s_data[start : start+80]
        if len(segment) < 80: continue
        if torch.abs(segment[:, 16]).max() > 0.05: break
    
    seq_total = 80
    warmup_len = 16
    full_s = dataset.flat_data[seq_id][0][start : start+seq_total].to(Config.DEVICE)
    full_a = dataset.flat_data[seq_id][1][start : start+seq_total].to(Config.DEVICE)
    
    pred_states = []
    current_state = full_s[0].unsqueeze(0).unsqueeze(0)
    h, c = None, None

    with torch.no_grad():
        for t in range(seq_total):
            current_action = full_a[t].unsqueeze(0).unsqueeze(0)
            x = torch.cat([current_state, current_action], dim=-1)
            if h is None: out, (h, c) = model.lstm(x)
            else: out, (h, c) = model.lstm(x, (h, c))
            next_pred = model.head(out)
            pred_states.append(next_pred.squeeze().cpu().numpy())
            if t < warmup_len: current_state = full_s[t+1].unsqueeze(0).unsqueeze(0)
            else: current_state = next_pred

    pred_states = np.array(pred_states)
    real_states = full_s.cpu().numpy()
    
    plt.figure(figsize=(15, 10))
    plt.suptitle(f"Epoch {epoch} Preview (SeqID: {seq_id})", fontsize=16)

    plt.subplot(2, 2, 1); plt.title("Player X")
    plt.plot(real_states[:, 0], 'k-', label='Real'); plt.plot(pred_states[:, 0], 'c--', label='Pred')
    plt.axvline(x=warmup_len, color='r', linestyle=':')
    
    plt.subplot(2, 2, 2); plt.title("Player Y")
    plt.plot(real_states[:, 1], 'k-', label='Real'); plt.plot(pred_states[:, 1], 'orange', linestyle='--', label='Pred')
    plt.axvline(x=warmup_len, color='r', linestyle=':')
    
    plt.subplot(2, 2, 3); plt.title("Boss X")
    plt.plot(real_states[:, 16], 'k-', label='Real'); plt.plot(pred_states[:, 16], 'm--', label='Pred')
    plt.axvline(x=warmup_len, color='r', linestyle=':')
    
    plt.subplot(2, 2, 4); plt.title("Boss State ID")
    min_v, max_v = Config.NORM_RANGES['boss_state_code']
    real_id = (real_states[:, 21]/2 + 0.5)*(max_v - min_v) + min_v
    pred_id = (pred_states[:, 21]/2 + 0.5)*(max_v - min_v) + min_v
    plt.plot(real_id, 'k-', label='Real'); plt.plot(pred_id, 'g--', label='Pred')
    plt.axvline(x=warmup_len, color='r', linestyle=':')
    
    plt.savefig(os.path.join(save_dir, f"epoch_{epoch:03d}.png"))
    plt.close()

# --- Training ---
def train():
    LOG_DIR = "./world/training_logs"
    if not os.path.exists(LOG_DIR): os.makedirs(LOG_DIR)
    DATA_DIR = "./world/training_data"
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.jsonl')]
    if not files: print(" No data."); return
    
    dataset = HKDataset(os.path.join(DATA_DIR, files[-1]))
    loader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    
    model = WorldModel(len(Config.STATE_KEYS), len(Config.ACTION_KEYS)).to(Config.DEVICE)
    
    model_path = "world_model_ep100.pth"
    if not os.path.exists(model_path):
        pth_files = [f for f in os.listdir(".") if f.startswith("world_model_") and f.endswith(".pth")]
        if pth_files: model_path = sorted(pth_files)[-1]
        else: model_path = None

    if model_path and os.path.exists(model_path):
        print(f"发现旧模型: {model_path}，正在加载权重进行微调...")
        model.load_state_dict(torch.load(model_path))
        # 微调模式：大幅降低学习率 (2e-4)
        current_lr = 0.0002 
        print(f"学习率已调整为: {current_lr}")
    else:
        print("未找到旧模型，开始从头训练...")
        current_lr = Config.LR

    optimizer = optim.Adam(model.parameters(), lr=current_lr)
    global_weights = torch.tensor(Config.LOSS_WEIGHTS, device=Config.DEVICE).view(1, 1, -1)

    print(f"Start Training on {Config.DEVICE}...")
    print(f"{'Epoch':<6} | {'Total Loss':<10} | {'HP Loss':<10} | {'BossPos Loss':<12}")
    print("-" * 50)

    for epoch in range(1, Config.EPOCHS + 1):
        model.train()
        total_loss = 0
        hp_loss_tracker = 0 # 专门记录血量 Loss
        boss_pos_loss_tracker = 0
        
        for s, a, target, mask in loader:
            s, a, target, mask = s.to(Config.DEVICE), a.to(Config.DEVICE), target.to(Config.DEVICE), mask.to(Config.DEVICE)
            
            optimizer.zero_grad()
            pred = model(s, a)
            
            # Loss 计算
            raw_diff = (pred - target) ** 2
            weighted_diff = raw_diff * global_weights * mask
            
            loss = weighted_diff.mean()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # 记录分项 (不带权重的原始 MSE)
            # HP 是 index 14
            hp_loss_tracker += raw_diff[:, :, 14].mean().item()
            # Boss Pos 是 index 16, 17
            boss_pos_loss_tracker += raw_diff[:, :, 16:18].mean().item()
            
        avg_loss = total_loss / len(loader)
        avg_hp = hp_loss_tracker / len(loader)
        avg_b_pos = boss_pos_loss_tracker / len(loader)
        
        print(f"{epoch:<6} | {avg_loss:.6f}   | {avg_hp:.6f}   | {avg_b_pos:.6f}")

        if epoch % 5 == 0:
            plot_preview(model, dataset, epoch, LOG_DIR)
        
        if epoch % 10 == 0:
            torch.save(model.state_dict(), f"world_model_finetuned_ep{epoch}.pth")

if __name__ == "__main__":
    train()