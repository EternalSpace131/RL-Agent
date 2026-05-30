import json
import torch
import numpy as np
from torch.utils.data import Dataset
from config import Config

class HKDataset(Dataset):
    def __init__(self, jsonl_path):
        self.samples = []
        self.load_data(jsonl_path)
        
    def load_data(self, path):
        print(f"Loading data from {path} ...")
        raw_data = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                try:
                    data = json.loads(line)
                    raw_data.append(data)
                except: pass
        
        print(f"Loaded {len(raw_data)} frames. Processing...")
        
        states, actions = [], []
        
        for item in raw_data:
            s_vec = []
            
            # 计算相对坐标 (Pre-calculation) 
            cx = item.get('cam_x', 0)
            cy = item.get('cam_y', 0)
            px = item.get('player_x', 0)
            py = item.get('player_y', 0)
            
            # 注入临时变量供后续归一化使用
            item['rel_player_x'] = px - cx
            item['rel_player_y'] = py - cy
            
            # 遍历配置进行归一化 
            for k in Config.STATE_KEYS:
                val = float(item.get(k, 0))
                
                #  归一化连续变量
                if k in Config.NORM_RANGES:
                    min_v, max_v = Config.NORM_RANGES[k]
                    # 线性映射到 0~1
                    val = (val - min_v) / (max_v - min_v + 1e-6)
                    # 裁剪到 0~1 之间 (防止数据溢出导致数值爆炸)
                    val = max(0.0, min(1.0, val))
                    # 映射到 -1~1 
                    val = (val - 0.5) * 2 
                
                # 布尔值直接转 0.0 或 1.0
                else:
                    val = 1.0 if val else 0.0
                
                s_vec.append(val)
            
            # 处理动作 
            a_vec = []
            for k in Config.ACTION_KEYS:
                a_vec.append(1.0 if item.get(k, False) else 0.0)
            
            states.append(s_vec)
            actions.append(a_vec)
            
        self.states = torch.tensor(states, dtype=torch.float32)
        self.actions = torch.tensor(actions, dtype=torch.float32)
        
        # 制作索引
        self.valid_indices = []
        for i in range(len(self.states) - Config.SEQ_LEN - Config.PREDICT_LEN):
            self.valid_indices.append(i)
            
        print(f"Dataset ready. Total sequences: {len(self)}")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        start_idx = self.valid_indices[idx]
        
        # Input: [t, t + seq_len]
        s_seq = self.states[start_idx : start_idx + Config.SEQ_LEN]
        a_seq = self.actions[start_idx : start_idx + Config.SEQ_LEN]
        
        target_s_seq = self.states[start_idx + 1 : start_idx + Config.SEQ_LEN + 1]
        
        return s_seq, a_seq, target_s_seq