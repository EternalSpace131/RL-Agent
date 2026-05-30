import torch
import matplotlib.pyplot as plt
import numpy as np
import os
from config import Config
from dataset import HKDataset
from train_physics import WorldModel 

def denormalize(val_norm, key):
    """把归一化的数值 (-1 ~ 1) 还原回真实数值"""
    min_v, max_v = Config.NORM_RANGES[key]
    # Dataset里是: (val - min)/(max-min) -> 0~1 -> (val-0.5)*2 -> -1~1
    # 反向: val_norm/2 + 0.5 -> 0~1 -> *scale + min
    return (val_norm / 2 + 0.5) * (max_v - min_v) + min_v

def find_interesting_event(dataset, event_type="player_hurt"):
    """
    扫描数据集，寻找血量变化的瞬间
    event_type: "player_hurt" 或 "boss_hurt"
    """
    print(f"正在扫描 {event_type} 事件...")
    
    target_idx = 14 if event_type == "player_hurt" else 20
    
    candidates = []
    for seq_id, (s_tensor, _, _) in enumerate(dataset.flat_data):
        s_np = s_tensor.numpy()
        
        # 计算差分 (后一帧 - 前一帧)
        diff = s_np[1:, target_idx] - s_np[:-1, target_idx]
        
        # 寻找突变点
        if event_type == "player_hurt":
            hits = np.where(diff < -0.05)[0] # 阈值
        # Boss HP 减少 (变负)
        else:
            hits = np.where(diff < -0.01)[0]
            
        for hit_idx in hits:
            if hit_idx > 20 and hit_idx < len(s_np) - 60:
                candidates.append((seq_id, hit_idx - 20)) 
                
    if not candidates:
        print("没找到相关事件，随机选择...")
        return dataset.valid_indices[np.random.randint(len(dataset))]
    
    # 随机选一个找到的事件
    chosen = candidates[np.random.randint(len(candidates))]
    print(f"找到 {len(candidates)} 个事件，展示其中之一 (Seq {chosen[0]})")
    return chosen

def visualize_resources():
    # 加载模型
    model = WorldModel(len(Config.STATE_KEYS), len(Config.ACTION_KEYS)).to(Config.DEVICE)
    model_path = "world_model_ep100.pth" 
    
    if not os.path.exists(model_path):
        # 尝试找最新的
        files = [f for f in os.listdir(".") if f.startswith("world_model_ep") and f.endswith(".pth")]
        if files: model_path = sorted(files)[-1]
        
    print(f"加载模型: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=Config.DEVICE))
    model.eval()

    # 加载数据
    data_files = [f for f in os.listdir("./world/training_data") if f.endswith('.jsonl')]
    dataset = HKDataset(os.path.join("./world/training_data", data_files[-1]))
    
    # 寻找两种事件
    events = {
        "Player Takes Damage": find_interesting_event(dataset, "player_hurt"),
        "Boss Takes Damage": find_interesting_event(dataset, "boss_hurt")
    }
    
    for title, (seq_id, start_idx) in events.items():
        # 准备数据
        seq_len = 80
        warmup = 30 
        
        s_data = dataset.flat_data[seq_id][0][start_idx : start_idx + seq_len].to(Config.DEVICE)
        a_data = dataset.flat_data[seq_id][1][start_idx : start_idx + seq_len].to(Config.DEVICE)
        
        # 推演
        pred_states = []
        current_state = s_data[0].unsqueeze(0).unsqueeze(0)
        h, c = None, None
        
        with torch.no_grad():
            for t in range(seq_len):
                current_action = a_data[t].unsqueeze(0).unsqueeze(0)
                x = torch.cat([current_state, current_action], dim=-1)
                
                if h is None: out, (h, c) = model.lstm(x)
                else: out, (h, c) = model.lstm(x, (h, c))
                
                next_pred = model.head(out)
                pred_states.append(next_pred.squeeze().cpu().numpy())
                
                if t < warmup:
                    current_state = s_data[t+1].unsqueeze(0).unsqueeze(0)
                else:
                    current_state = next_pred

        # 数据转换 (Denormalize)
        pred_np = np.array(pred_states)
        real_np = s_data.cpu().numpy()
        
        # 提取并还原数值
        p_hp_real = denormalize(real_np[:, 14], 'player_hp')
        p_hp_pred = denormalize(pred_np[:, 14], 'player_hp')
        
        b_hp_real = denormalize(real_np[:, 20], 'boss_hp')
        b_hp_pred = denormalize(pred_np[:, 20], 'boss_hp')
        
        p_soul_real = denormalize(real_np[:, 15], 'player_soul')
        p_soul_pred = denormalize(pred_np[:, 15], 'player_soul')

        plt.figure(figsize=(15, 5))
        plt.suptitle(f"Event: {title}", fontsize=16)
        
        # Player HP
        plt.subplot(1, 3, 1)
        plt.plot(p_hp_real, 'k-', linewidth=2, label='Real HP')
        plt.plot(p_hp_pred, 'r--', linewidth=2, label='Pred HP')
        plt.axvline(x=warmup, color='gray', linestyle=':', label='Start Dreaming')
        plt.title("Player HP (8 Masks)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # Boss HP
        plt.subplot(1, 3, 2)
        plt.plot(b_hp_real, 'k-', linewidth=2, label='Real Boss HP')
        plt.plot(b_hp_pred, 'm--', linewidth=2, label='Pred Boss HP')
        plt.axvline(x=warmup, color='gray', linestyle=':')
        plt.title("Boss HP (~900)")
        plt.grid(True, alpha=0.3)
        
        # Player Soul
        plt.subplot(1, 3, 3)
        plt.plot(p_soul_real, 'k-', linewidth=2, label='Real Soul')
        plt.plot(p_soul_pred, 'c--', linewidth=2, label='Pred Soul')
        plt.axvline(x=warmup, color='gray', linestyle=':')
        plt.title("Player Soul (0-99)")
        plt.grid(True, alpha=0.3)
        
        save_name = f"resource_test_{title.replace(' ', '_')}.png"
        plt.savefig(save_name)
        print(f"图片已保存: {save_name}")
        plt.close()

if __name__ == "__main__":
    visualize_resources()