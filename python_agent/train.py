import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import socket
import json
import random
import time
import sys
import traceback
import numpy as np
import torch
import matplotlib.pyplot as plt
import logging
import cv2          
import mss          

from collections import deque
from pynput.keyboard import Key, Controller
from dqn_agent import DuelingDQNAgent


from yolo.yolo_model import load_yolo_model, predict_yolo_state
from world.model import BossWorldModel

def setup_logging():
    log_format = "%(asctime)s [%(levelname)-5.5s]  %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_format,
        handlers=[logging.FileHandler("python_training_log.txt", mode='w'), logging.StreamHandler(sys.stdout)])
    logging.info("开始训练")

# 按键与动作
KEY_JUMP, KEY_ATTACK, KEY_DASH = 'k', 'j', 'l'
KEY_LEFT, KEY_RIGHT, KEY_CAST = 'a', 'd', 'u'
KEY_UP, KEY_DOWN = 'w', 's'

ACTIONS_MAP = {
    0: "不动", 1: "跳跃/二段跳", 2: "普通攻击", 3: "冲刺",
    4: "向右移动", 5: "向左移动", 6: "向右攻击", 7: "向左攻击",
    8: "向上攻击", 9: "向下攻击", 10: "火球", 11: "尖叫", 12: "下砸"
}
ACTION_DURATIONS = {0:0.1, 1:0.25, 2:0.35, 3:0.2, 4:0.1, 5:0.1, 6:0.35, 7:0.35, 8:0.35, 9:0.35, 10:0.5, 11:0.6, 12:0.6}
ACTION_IDS = list(ACTIONS_MAP.keys())
NUM_ACTIONS = len(ACTION_IDS)

# 状态维度定义
STATE_KEYS = [
    "player_health", "player_x", "player_y", "player_soul",
    "can_cast", "casting", "has_fireball", "has_shriek",
    "has_dive", "accepting_input", "on_ground", "on_wall", "boss_hp",
    "boss_x", "boss_y", "shadow_dash_timer", "dash_cooldown_timer", 
    "can_dark_dash", "is_dashing", "is_invulnerable"
]

PHYSICAL_STATE_SIZE = len(STATE_KEYS)  # 20 维
YOLO_STATE_SIZE = 8                    # YOLO 输出 8 维
WM_STATE_SIZE = 8                      # WM 预测输出 8 维
AUGMENTED_STATE_SIZE = PHYSICAL_STATE_SIZE + YOLO_STATE_SIZE + WM_STATE_SIZE # 总共 36 维

# --- 房间边界 ---
ROOM_X_MIN, ROOM_X_MAX = 15.27, 37.73
ROOM_Y_MIN, ROOM_Y_MAX = 28.41, 45.16
ROOM_X_RANGE, ROOM_Y_RANGE = ROOM_X_MAX - ROOM_X_MIN, ROOM_Y_MAX - ROOM_Y_MIN

def process_game_state(game_state):
    """提取并归一化物理状态"""
    state_vector = []
    for key in STATE_KEYS:
        value = game_state.get(key, 0)
        if isinstance(value, bool): value = 1.0 if value else 0.0
        # 归一化
        if key == 'player_health': value /= 9.0
        elif key == 'player_soul': value /= 99.0
        elif key == 'boss_hp': value /= 900.0
        elif key in ['player_x', 'boss_x']: value = np.clip((value - ROOM_X_MIN) / ROOM_X_RANGE, 0.0, 1.0)
        elif key in ['player_y', 'boss_y']: value = np.clip((value - ROOM_Y_MIN) / ROOM_Y_RANGE, 0.0, 1.0)
        state_vector.append(value)
    return np.array(state_vector, dtype=np.float32)

def calculate_action_based_reward(action_id, prev_state, current_state):
    action_reward = 0
    boss_x, player_x = current_state.get('boss_x', 0), current_state.get('player_x', 0)
    boss_y, player_y = current_state.get('boss_y', 0), current_state.get('player_y', 0)
    x_diff, y_diff = boss_x - player_x, boss_y - player_y
    distance = np.sqrt(x_diff**2 + y_diff**2)
    
    if action_id in [6, 7, 8, 9]:
        if 1.0 < distance < 4.0:
            action_reward += 0.3
            if action_id == 6: action_reward += 20 if x_diff > 0 else -10
            elif action_id == 7: action_reward += 20 if x_diff < 0 else -10
            elif action_id == 8: action_reward += 20 if y_diff > 1.0 else -10
            elif action_id == 9: action_reward += 20 if y_diff < -1.0 else -10
    elif action_id in [10, 11, 12]:
        if current_state.get('player_soul', 0) < 33: action_reward -= 5.0
        else:
            if action_id == 10: action_reward += 20.0 if abs(y_diff) < 1.0 else -5.0
            if 2.0 < distance < 5.0:
                if action_id == 11: action_reward += 20.0 if abs(x_diff) < 5 and boss_y > player_y else -5.0
                elif action_id == 12: action_reward += 20.0 if abs(x_diff) < 5 and boss_y <= player_y + 2 else -5.0
    elif action_id in [4, 5]:
        if distance > 5.0: action_reward -= 5
        elif distance < 1.0: action_reward -= 7
        else: action_reward += 5
    elif action_id == 3:
        if (current_state.get("can_dark_dash", 0) and distance < 1.0 and current_state.get("is_dashing", 0)) or current_state.get("is_invulnerable", 0):
            action_reward += 10.0
        if current_state.get("is_dashing", 0) and distance > 2.0: action_reward += 1.0  
        if current_state.get("is_dashing", 0) and player_x == prev_state.get('player_x', 0): action_reward -= 10.0
    return action_reward

def calculate_reward_and_done(prev_state, current_state, action_id=None):
    if not prev_state or not current_state: return 0, False
    player_dead = (prev_state.get('player_health', 0) > 0 and current_state.get('player_health', 0) == 0)
    boss_dead = (prev_state.get('boss_hp', 0) > 0 and current_state.get('boss_hp', 0) == 0)
    
    reward = 0
    boss_damage = prev_state.get('boss_hp', 0) - current_state.get('boss_hp', 0)
    if boss_damage > 0: reward += boss_damage * 3.0
    player_damage = prev_state.get('player_health', 0) - current_state.get('player_health', 0)
    if player_damage > 0: reward -= player_damage * 2.0
    
    if boss_dead: reward += 100.0
    if player_dead: reward -= 100.0
    if action_id is not None: reward += calculate_action_based_reward(action_id, prev_state, current_state)
    return reward, (player_dead or boss_dead)

def press_key_for_action(keyboard, action_id, game_state, current_move_key):
    if action_id == 1: keyboard.press(KEY_JUMP); time.sleep(0.02); keyboard.release(KEY_JUMP)
    elif action_id == 3: keyboard.press(KEY_DASH); time.sleep(0.02); keyboard.release(KEY_DASH)
    elif action_id == 6:
        if current_move_key == KEY_LEFT: keyboard.release(KEY_LEFT)
        keyboard.press(KEY_RIGHT); keyboard.press(KEY_ATTACK); time.sleep(0.02); keyboard.release(KEY_ATTACK); keyboard.release(KEY_RIGHT)
        if current_move_key == KEY_LEFT: keyboard.press(KEY_LEFT)
    elif action_id == 7:
        if current_move_key == KEY_RIGHT: keyboard.release(KEY_RIGHT)
        keyboard.press(KEY_LEFT); keyboard.press(KEY_ATTACK); time.sleep(0.02); keyboard.release(KEY_ATTACK); keyboard.release(KEY_LEFT)
        if current_move_key == KEY_RIGHT: keyboard.press(KEY_RIGHT)
    elif action_id == 8:
        keyboard.press(KEY_UP); keyboard.press(KEY_ATTACK); time.sleep(0.02); keyboard.release(KEY_ATTACK); keyboard.release(KEY_UP)
    elif action_id == 9:
        keyboard.press(KEY_DOWN); keyboard.press(KEY_ATTACK); time.sleep(0.02); keyboard.release(KEY_ATTACK); keyboard.release(KEY_DOWN)
    elif action_id == 10: keyboard.press(KEY_CAST); time.sleep(0.02); keyboard.release(KEY_CAST)
    elif action_id == 11: keyboard.press(KEY_UP); keyboard.press(KEY_CAST); time.sleep(0.02); keyboard.release(KEY_CAST); keyboard.release(KEY_UP)
    elif action_id == 12: keyboard.press(KEY_DOWN); keyboard.press(KEY_CAST); time.sleep(0.02); keyboard.release(KEY_CAST); keyboard.release(KEY_DOWN)
    elif action_id == 4:
        if current_move_key == KEY_LEFT: keyboard.release(KEY_LEFT)
        if current_move_key != KEY_RIGHT: keyboard.press(KEY_RIGHT)
        current_move_key = KEY_RIGHT
    elif action_id == 5:
        if current_move_key == KEY_RIGHT: keyboard.release(KEY_RIGHT)
        if current_move_key != KEY_LEFT: keyboard.press(KEY_LEFT)
        current_move_key = KEY_LEFT
    elif action_id == 0:
        if current_move_key == KEY_RIGHT: keyboard.release(KEY_RIGHT)
        if current_move_key == KEY_LEFT: keyboard.release(KEY_LEFT)
        current_move_key = None
    return current_move_key

def release_all_keys(keyboard):
    for code in range(256):
        try: keyboard.release(chr(code))
        except: pass
    for key in [KEY_JUMP, KEY_LEFT, KEY_RIGHT, KEY_UP, KEY_DOWN, KEY_ATTACK, KEY_DASH, KEY_CAST]:
        try: keyboard.release(key)
        except: pass

def main_train():
    setup_logging()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = DuelingDQNAgent(state_size=AUGMENTED_STATE_SIZE, num_actions=NUM_ACTIONS, frame_stack=4)
    
    # 加载视觉与世界模型
    try: yolo_model = load_yolo_model("yolo/yoloAI/hornet_v1_run/weights/best.pt", device=device)
    except Exception as e: print(f"--- YOLO 加载失败，视觉特征置 0: {e} ---"); yolo_model = None

    try:
        wm_model = BossWorldModel(input_dim=13, hidden_dim=64, num_layers=2, num_classes=8).to(device)
        wm_model.load_state_dict(torch.load("world/boss_model_ep20.pth", map_location=device))
        wm_model.eval()
    except Exception as e: print(f"--- World Model 加载失败，预测特征置 0: {e} ---"); wm_model = None

    sct = mss.mss()
    wm_seq_buffer = deque(maxlen=10)

    # 载入存档
    rewards_history = []
    if os.path.exists("rewards_history.txt"):
        with open("rewards_history.txt", "r") as f: rewards_history = [float(line.strip()) for line in f.readlines()]
    try: agent.model.load_state_dict(torch.load("best_model.pth"))
    except: pass
    start_episode = len(rewards_history)
    try: 
        with open("epsilon_state.txt", "r") as f: agent.epsilon = float(f.read())
    except: pass

    best_avg_reward = -float("inf")
    plt.ion()
    keyboard = Controller()
    HOST, PORT = '127.0.0.1', 54321

    def build_augmented_state(physical_vec):
        yolo_one_hot = np.zeros(YOLO_STATE_SIZE, dtype=np.float32)
        if yolo_model is not None:
            try:
                img_bgr = cv2.cvtColor(np.array(sct.grab(sct.monitors[1])), cv2.COLOR_BGRA2BGR)
                yolo_class_id = predict_yolo_state(yolo_model, img_bgr, device)
                if 0 <= yolo_class_id < YOLO_STATE_SIZE: yolo_one_hot[yolo_class_id] = 1.0
            except Exception: pass

        wm_one_hot = np.zeros(WM_STATE_SIZE, dtype=np.float32)
        wm_features = physical_vec[:13] 
        wm_seq_buffer.append(wm_features)
        
        if wm_model is not None and len(wm_seq_buffer) > 0:
            seq_tensor = torch.tensor(np.array(wm_seq_buffer), dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                wm_logits = wm_model(seq_tensor)
                wm_pred_id = torch.argmax(wm_logits, dim=1).item()
                if 0 <= wm_pred_id < WM_STATE_SIZE: wm_one_hot[wm_pred_id] = 1.0

        return np.concatenate([physical_vec, yolo_one_hot, wm_one_hot], axis=0)

    print(f"--- 服务器准备监听 {HOST}:{PORT} ---")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.listen()
        
        conn = None
        while conn is None:
            try: conn, addr = s.accept()
            except BlockingIOError: time.sleep(0.5)

        conn.setblocking(True)
        with conn:
            for episode in range(start_episode, 500):
                print(f"\n[回合 {episode + 1:03d}] --- 等待 Boss ---")
                current_move_key = None
                
                # 阻塞前清空缓存
                conn.setblocking(False)
                try: 
                    while True: conn.recv(4096)
                except BlockingIOError: pass
                conn.setblocking(True)

                while True:
                    data_bytes = conn.recv(4096)
                    if not data_bytes: raise ConnectionError("断开连接")
                    try:
                        last_message = data_bytes.decode('utf-8').split('}')[-2] + '}'
                        current_game_state = json.loads(last_message)
                    except Exception: continue

                    if current_game_state.get('boss_hp', 0) > 0:
                        prev_game_state = current_game_state
                        wm_seq_buffer.clear()
                        
                        # 初始化序列与状态
                        physical_state = process_game_state(current_game_state)
                        initial_augmented_state = build_augmented_state(physical_state)
                        
                        agent.reset_state_buffer(initial_augmented_state)
                        current_stacked = agent.get_current_stacked_state()
                        break 
                    else: time.sleep(0.1)
                
                total_reward = 0
                done = False
                
                while not done: 
                    # 决策
                    action_index = agent.select_action(current_stacked)
                    action_id = ACTION_IDS[action_index]
                    
                    # 执行
                    current_move_key = press_key_for_action(keyboard, action_id, prev_game_state, current_move_key)
                    time.sleep(ACTION_DURATIONS.get(action_id, 0.1))

                    # 吸收堆积包
                    conn.setblocking(False)
                    try:
                        while True: conn.recv(4096)
                    except BlockingIOError: pass
                    conn.setblocking(True)

                    data_bytes = conn.recv(4096)
                    if not data_bytes: break
                    try:
                        last_message = data_bytes.decode('utf-8').split('}')[-2] + '}'
                        next_game_state = json.loads(last_message)
                    except Exception: continue

                    # 构建 Next State & Reward
                    reward, done = calculate_reward_and_done(prev_game_state, next_game_state, action_id)
                    next_physical_state = process_game_state(next_game_state)
                    next_augmented_state = build_augmented_state(next_physical_state)
                    
                    # 时序推演
                    next_stacked = agent.step_state_buffer(next_augmented_state)

                    # 存储并训练
                    agent.store((current_stacked, action_index, reward, next_stacked, done))
                    agent.train_step()
                    
                    current_stacked = next_stacked
                    prev_game_state = next_game_state
                    total_reward += reward
                    
                    if done: release_all_keys(keyboard)
                
                rewards_history.append(total_reward)
                agent.decay_epsilon()
                avg_reward = np.mean(rewards_history[-20:])

                print(f"[回合 {episode+1}] 奖励: {total_reward:.2f}, 平均: {avg_reward:.2f}")

                if avg_reward > best_avg_reward:
                    best_avg_reward = avg_reward
                    torch.save(agent.model.state_dict(), "best_model.pth")
                if (episode + 1) % 100 == 0: torch.save(agent.model.state_dict(), f"checkpoint_{episode+1}.pth")

                with open("rewards_history.txt", "w") as f:
                    for r in rewards_history: f.write(f"{r}\n")
                with open("epsilon_state.txt", "w") as f: f.write(str(agent.epsilon))

                if done:
                    time.sleep(5) 
                    keyboard.press(KEY_ATTACK); time.sleep(0.02); keyboard.release(KEY_ATTACK); time.sleep(2)
                    keyboard.press(KEY_DOWN); time.sleep(0.02); keyboard.release(KEY_DOWN); time.sleep(2) 
                    keyboard.press(KEY_JUMP); time.sleep(0.02); keyboard.release(KEY_JUMP)

if __name__ == "__main__":
    try: main_train()
    except KeyboardInterrupt: print("终止训练")
    except Exception as e: traceback.print_exc()
    finally: release_all_keys(Controller())