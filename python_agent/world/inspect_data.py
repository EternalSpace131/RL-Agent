import json
import os
import numpy as np

def inspect_data():
    DATA_DIR = "./training_data"
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.jsonl')]
    if not files:
        print("数据不存在")
        return
    
    # 读取最新的文件
    data_path = os.path.join(DATA_DIR, files[-1])
    print(f"正在读取数据: {data_path}")
    
    total_frames = 0
    boss_active_frames = 0
    boss_states = {}
    
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            try:
                data = json.loads(line)
                total_frames += 1
                
                # 检查 Boss 是否存在
                has_boss = data.get('boss_exists', False)
                
                if has_boss:
                    boss_active_frames += 1
                    
                    # 统计状态分布
                    state = data.get('boss_state', 'None')
                    boss_states[state] = boss_states.get(state, 0) + 1
                    
            except: pass
            
    print("-" * 40)
    print(f"总帧数: {total_frames}")
    print(f"Boss 在场帧数: {boss_active_frames}")
    
    if total_frames > 0:
        ratio = (boss_active_frames / total_frames) * 100
        print(f"Boss 数据占比: {ratio:.2f}%")
        
        if ratio < 20:
            print("Boss 数据不足！！！")
        else:
            print("数据分布正常。")
            
    print("-" * 40)
    print("Boss 状态分布 (Top 10):")
    # 按出现次数排序
    sorted_states = sorted(boss_states.items(), key=lambda x: x[1], reverse=True)
    for state, count in sorted_states:
        print(f"  - {state}: {count}")

if __name__ == "__main__":
    inspect_data()