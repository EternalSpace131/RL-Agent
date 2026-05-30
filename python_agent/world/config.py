import torch

class Config:
    SEQ_LEN = 16
    PREDICT_LEN = 5
    BATCH_SIZE = 64
    HIDDEN_DIM = 256
    LAYERS = 2
    
    LR = 1e-3 
    EPOCHS = 50 
    
    DEVICE = "cpu"

    # Boss 状态机映射
    BOSS_STATE_MAP = {
        "Idle": 0, "Turn": 0, "Land": 0, "Land Y": 0, "Hard Land": 0, 
        "Wall L": 0, "Wall R": 0, "Dmg Idle": 0, "Dmg Response": 0, "Wake": 0, "Flourish": 0,
        "Init": 0, "Pause": 0, "Escalation": 0, "Music": 0,
        
        "GDash Antic": 1, "ADash Antic": 1, "Jump Antic": 1, "Run Antic": 1,
        "Set ADash": 1, "Set Jump Only": 1, "Set Sphere A": 1, "Aim Jump": 1, "Re Aim": 1, "Aim Sphere Jump": 1,
        "G Dash": 2, "GDash Recover1": 2, "GDash Recover2": 2, "A Dash": 2, "Hit Roof": 2,
        "Jump": 3, "High Jump": 3, "In Air": 3, "Jump L": 3, "Jump R": 3,
        "Throw Antic": 4, "Throw": 4, "Thrown": 4, "Throw Recover": 4,
        "Sphere Antic G": 5, "Sphere": 5, "Sphere Recover": 5, "Sphere Antic A": 5, "Sphere A": 5, "Sphere Recover A": 5, "Sphere A End": 5,
        "Stun Start": 6, "Stun Air": 6, "Stun Land": 6, "Stun Recover": 6,
        "Evade Antic": 7, "Evade": 7, "Evade Land": 7, "After Evade": 7,
        "Run": 8
    }

    # 特征空间定义
    STATE_KEYS = [
        'rel_player_x', 'rel_player_y',  # 0-1
        'player_vx', 'player_vy',        # 2-3
        'can_accept_input', 'is_attacking', 'is_casting', 'is_recoiling', # 4-7
        'on_ground', 'on_wall', 'is_dashing', 'is_invulnerable', # 8-11
        'cd_dash', 'cd_shadow_dash',     # 12-13
        'player_hp', 'player_soul',      # 14-15
        
        'rel_boss_x', 'rel_boss_y',      # 16-17
        'boss_vx', 'boss_vy',            # 18-19
        'boss_hp',                       # 20
        'boss_state_code'                # 21
    ]
    BOSS_START_IDX = 16

    # 损失函数权重分布
    LOSS_WEIGHTS = [
        10.0, 10.0,         # Player Pos
        1.0, 1.0,           # Player Vel
        1.0, 1.0, 1.0, 1.0, # Locks
        0.5, 0.5, 0.5, 0.5, # Flags
        0.5, 0.5,           # Cooldowns
        
        5.0, 2.0,           # Player HP, Soul
        
        10.0, 10.0,         # Boss Pos
        1.0, 1.0,           # Boss Vel
        1.0,                # Boss HP
        20.0                # Boss State
    ]

    ACTION_KEYS = [
        'input_left', 'input_right', 'input_up', 'input_down',
        'input_jump', 'input_dash', 'input_attack', 'input_cast'
    ]

    # 归一化边界值
    NORM_RANGES = {
        'rel_player_x': (-15.0, 15.0), 'rel_player_y': (-10.0, 10.0),
        'player_vx': (-25.0, 25.0), 'player_vy': (-30.0, 30.0),
        'cd_dash': (0.0, 1.0), 'cd_shadow_dash': (0.0, 2.0),
        'player_hp': (0, 9), 'player_soul': (0, 99),
        
        'rel_boss_x': (-20.0, 20.0), 'rel_boss_y': (-15.0, 15.0),
        'boss_vx': (-25.0, 25.0), 'boss_vy': (-30.0, 30.0),
        'boss_hp': (0, 1000), 
        'boss_state_code': (0.0, 8.0)
    }