import json
import torch
import numpy as np
from torch.utils.data import Dataset
from config import Config

class HKDataset(Dataset):
    def __init__(self, jsonl_path):
        self.flat_data = [] 
        self.valid_indices = []
        self.load_and_process_data(jsonl_path)
        
    def load_and_process_data(self, path):
        print(f"Loading data from {path} ...")
        raw_frames = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                try:
                    data = json.loads(line)
                    state = data.get('boss_state', 'None')
                    if state == 'Dead' or "GG" in state: continue
                    raw_frames.append(data)
                except: pass
        
        print(f"   -> Loaded {len(raw_frames)} frames. Processing...")
        
        processed_data = []
        for item in raw_frames:
            cx, cy = item.get('cam_x', 0), item.get('cam_y', 0)
            px, py = item.get('player_x', 0), item.get('player_y', 0)
            bx, by = item.get('boss_x', 0), item.get('boss_y', 0)
            
            item['rel_player_x'] = px - cx
            item['rel_player_y'] = py - cy
            item['rel_boss_x'] = bx - cx
            item['rel_boss_y'] = by - cy
            
            raw_state = item.get('boss_state', 'None')
            mapped_id = Config.BOSS_STATE_MAP.get(raw_state, 0)
            item['boss_state_code'] = float(mapped_id)
            
            mask_vec = [1.0] * len(Config.STATE_KEYS)
            if not item.get('boss_exists', False):
                for i in range(Config.BOSS_START_IDX, len(Config.STATE_KEYS)):
                    mask_vec[i] = 0.0
            
            s_vec = []
            for k in Config.STATE_KEYS:
                val = float(item.get(k, 0))
                if k in Config.NORM_RANGES:
                    min_v, max_v = Config.NORM_RANGES[k]
                    val = (val - min_v) / (max_v - min_v + 1e-6)
                    val = max(0.0, min(1.0, val))
                    val = (val - 0.5) * 2
                else:
                    val = 1.0 if val else 0.0
                s_vec.append(val)
                
            a_vec = []
            for k in Config.ACTION_KEYS:
                a_vec.append(1.0 if item.get(k, False) else 0.0)
                
            processed_data.append({'s': s_vec, 'a': a_vec, 'm': mask_vec, 'raw': item})

        current_seq_s, current_seq_a, current_seq_m = [], [], []
        last_item = None
        
        for i, curr in enumerate(processed_data):
            is_cut = False
            if last_item is not None:
                dist = np.sqrt((curr['raw']['player_x'] - last_item['raw']['player_x'])**2 + 
                               (curr['raw']['player_y'] - last_item['raw']['player_y'])**2)
                dt_jump = curr['raw'].get('dt', 0) > 0.1
                if dist > 5.0 or dt_jump: is_cut = True
            
            if is_cut:
                self._save_sequence(current_seq_s, current_seq_a, current_seq_m)
                current_seq_s, current_seq_a, current_seq_m = [], [], []
            
            current_seq_s.append(curr['s'])
            current_seq_a.append(curr['a'])
            current_seq_m.append(curr['m'])
            last_item = curr
            
        self._save_sequence(current_seq_s, current_seq_a, current_seq_m)
        print(f" Dataset Ready: {len(self.flat_data)} sequences.")

    def _save_sequence(self, s, a, m):
        needed_len = Config.SEQ_LEN + Config.PREDICT_LEN
        if len(s) > needed_len:
            s_tensor = torch.tensor(s, dtype=torch.float32)
            a_tensor = torch.tensor(a, dtype=torch.float32)
            m_tensor = torch.tensor(m, dtype=torch.float32)
            seq_id = len(self.flat_data)
            self.flat_data.append((s_tensor, a_tensor, m_tensor))
            for k in range(len(s) - needed_len):
                self.valid_indices.append((seq_id, k))

    def __len__(self): return len(self.valid_indices)

    def __getitem__(self, idx):
        seq_id, start = self.valid_indices[idx]
        s_data, a_data, m_data = self.flat_data[seq_id]
        end_input = start + Config.SEQ_LEN
        s_seq = s_data[start : end_input]
        a_seq = a_data[start : end_input]
        target_s_seq = s_data[start+1 : end_input+1]
        target_mask = m_data[start+1 : end_input+1]
        return s_seq, a_seq, target_s_seq, target_mask