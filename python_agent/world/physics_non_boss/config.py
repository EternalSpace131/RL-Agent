import torch

class Config:
    SEQ_LEN = 16          # 过去 16 帧 (0.8s)
    PREDICT_LEN = 5       # 预测未来 5 帧 (0.25s) 
    BATCH_SIZE = 64
    HIDDEN_DIM = 256
    LAYERS = 2
    LR = 1e-3
    EPOCHS = 50
    DEVICE = "cpu"

    STATE_KEYS = [
        # 1. 相对坐标 (将在 dataset.py 中计算)
        'rel_player_x', 'rel_player_y', 
        
        # 2. 物理量
        'player_vx', 'player_vy', 
        
        # 3. 状态锁 (Boolean -> 0/1)
        'can_accept_input', 'is_attacking', 'is_casting', 'is_recoiling',
        
        # 4. 标志位 (Boolean -> 0/1)
        'on_ground', 'on_wall', 'is_dashing', 'is_invulnerable',
        
        # 5. 冷却
        'cd_dash', 'cd_shadow_dash',
        
        # 6. 资源
        'player_hp', 'player_soul'
    ]
    
    ACTION_KEYS = [
        'input_left', 'input_right', 'input_up', 'input_down',
        'input_jump', 'input_dash', 'input_attack', 'input_cast'
    ]

    NORM_RANGES = {
        'rel_player_x': (-15.0, 15.0), 
        'rel_player_y': (-10.0, 10.0),
        
        # 速度: 跑动 8.3，下落 -20.9
        'player_vx': (-25.0, 25.0), 
        'player_vy': (-30.0, 30.0),
        
        # 冷却: 普通冲刺 ~0.6s，黑冲 ~1.5s
        'cd_dash': (0.0, 1.0),
        'cd_shadow_dash': (0.0, 2.0),
        
        # 资源
        'player_hp': (0, 9),    #  0-9 血
        'player_soul': (0, 99)  # 0-99 魂
    }