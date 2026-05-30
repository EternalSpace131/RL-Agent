import socket
import json
import base64
import os
import time
import struct
import numpy as np
import cv2

HOST = '127.0.0.1'
PORT = 5005             
SAVE_DIR = "data/hornet_fsm.pkl"
SHOW_PREVIEW = True    

SIZE_RULES = {
    # Class 0: Idle (待机)
    0: (1.2, 1.1),  

    # Class 1: Prep (前摇)
    1: (1.5, 1.2),  

    # Class 2: Dash (冲刺) 
    2: (3.2, 1.4),  

    # Class 3: Jump (跳跃) 
    3: (1.4, 1.4),  

    # Class 4: Throw (投掷)
    4: (2.8, 1.5),  

    # Class 5: Sphere (灵丝风暴 AOE)
    5: (4.0, 2.0),  

    # Class 6: Stunned (硬直)
    6: (1.1, 1.1),  

    # Class 7: Evade (后撤) 
    7: (1.8, 1.2),  
}

DEFAULT_EXPAND = (1.4, 1.3) # 未定义状态的默认值

#状态映射字典 (FSM -> YOLO)
FSM_TO_YOLO_MAP = {
    # 忽略的状态
    "Init": None, "Pause": None, "Escalation": None, "Music": None,
    "Lock?": None, "Lock L": None, "Lock R": None, "Lock UL": None, "Lock UR": None,
    "Move Choice A": None, "Move Choice B": None, "Can Throw?": None,
    "Flip?": None, "G Sphere?": None, "Do Sphere?": None, "Run Away?": None,
    "GG Intro 1": None, "GG Fall": None, "GG Land": None, "GG Reset": None,
    "Inert": None,

    # --- 0: Idle ---
    "Idle": 0, "Turn": 0, "Run": 0, "Land": 0, "Land Y": 0, 
    "Hard Land": 0, "Wall L": 0, "Wall R": 0, "Dmg Idle": 0, "Dmg Response": 0,
    "Wake": 0, "Flourish": 0,

    # --- 1: Prep ---
    "GDash Antic": 1, "ADash Antic": 1, "Jump Antic": 1, "Run Antic": 1,
    "Set ADash": 1, "Set Jump Only": 1, "Set Sphere A": 1,
    "Aim Jump": 1, "Re Aim": 1, "Aim Sphere Jump": 1,

    # --- 2: Dash ---
    "G Dash": 2, "GDash Recover1": 2, "GDash Recover2": 2,
    "A Dash": 2, "Hit Roof": 2,

    # --- 3: Jump ---
    "Jump": 3, "High Jump": 3, "In Air": 3, "Jump L": 3, "Jump R": 3,

    # --- 4: Throw ---
    "Throw Antic": 4, "Throw": 4, "Thrown": 4, "Throw Recover": 4,

    # --- 5: Sphere ---
    "Sphere Antic G": 5, "Sphere": 5, "Sphere Recover": 5,
    "Sphere Antic A": 5, "Sphere A": 5, "Sphere Recover A": 5, "Sphere A End": 5,

    # --- 6: Stunned ---
    "Stun Start": 6, "Stun Air": 6, "Stun Land": 6, "Stun Recover": 6,

    # --- 7: Evade ---
    "Evade Antic": 7, "Evade": 7, "Evade Land": 7, "After Evade": 7,
}

CLASS_NAMES = ["Idle", "Prep", "Dash", "Jump", "Throw", "Sphere", "Stunned", "Evade"]

class DataCollector:
    def __init__(self):
        self.setup_directories()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((HOST, PORT))
        self.sock.listen(1)
        self.conn = None
        self.sample_count = 0
        print(f"[*] Server listening on {HOST}:{PORT}")
        print(f"[*] Save directory: {os.path.abspath(SAVE_DIR)}")
        print(f"[*] Loaded V3.1 Size Rules (Optimized based on screenshots).")

    def setup_directories(self):
        os.makedirs(os.path.join(SAVE_DIR, "images"), exist_ok=True)
        os.makedirs(os.path.join(SAVE_DIR, "labels"), exist_ok=True)
        with open(os.path.join(SAVE_DIR, "classes.txt"), "w") as f:
            for idx, name in enumerate(CLASS_NAMES):
                f.write(f"{name}\n")

    def recv_bytes(self, n):
        data = b''
        while len(data) < n:
            packet = self.conn.recv(n - len(data))
            if not packet: return None
            data += packet
        return data

    def process_data(self):
        try:
            while True:
                #  接收长度头
                len_bytes = self.recv_bytes(4)
                if not len_bytes: break
                msg_len = struct.unpack('>I', len_bytes)[0]

                #  接收 JSON 内容
                json_bytes = self.recv_bytes(msg_len)
                if not json_bytes: break
                
                data = json.loads(json_bytes.decode('utf-8'))
                self.handle_frame(data)

        except Exception as e:
            print(f"[Error] Connection lost or error: {e}")
        finally:
            if self.conn: self.conn.close()
            cv2.destroyAllWindows()

    def handle_frame(self, data):
        fsm_state = data.get("fsm_state", "")
        
        # 查表
        if fsm_state not in FSM_TO_YOLO_MAP: return
        class_id = FSM_TO_YOLO_MAP[fsm_state]
        if class_id is None: return

        # 解码图片
        img_b64 = data.get("image_data", "")
        if not img_b64: return
        img_bytes = base64.b64decode(img_b64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None: return

        raw_bbox = data.get("boss_position", {})
        ux, uy, uw, uh = raw_bbox['x'], raw_bbox['y'], raw_bbox['w'], raw_bbox['h']

        # 获取当前状态的专用膨胀系数
        expand_w, expand_h = SIZE_RULES.get(class_id, DEFAULT_EXPAND)

        # 翻转 Y 轴并膨胀
        center_x = ux
        center_y = 1.0 - uy 
        final_w = uw * expand_w
        final_h = uh * expand_h

        # 截断保护
        if final_w > 1.0: final_w = 1.0
        if final_h > 1.0: final_h = 1.0

        yolo_x = center_x
        yolo_y = center_y
        yolo_w = final_w
        yolo_h = final_h

        # 过滤微小框
        if yolo_w <= 0.001 or yolo_h <= 0.001: return

        #保存
        timestamp = int(time.time() * 1000)
        filename = f"{timestamp}_{self.sample_count}"
        
        cv2.imwrite(os.path.join(SAVE_DIR, "images", f"{filename}.jpg"), img)
        
        label_str = f"{class_id} {yolo_x:.6f} {yolo_y:.6f} {yolo_w:.6f} {yolo_h:.6f}"
        with open(os.path.join(SAVE_DIR, "labels", f"{filename}.txt"), "w") as f:
            f.write(label_str)

        self.sample_count += 1
        if self.sample_count % 20 == 0:
            print(f"[*] Saved {self.sample_count} | {CLASS_NAMES[class_id]} (x{expand_w}, x{expand_h})")

        # 可视化
        if SHOW_PREVIEW:
            h_img, w_img = img.shape[:2]
            cx, cy = int(yolo_x * w_img), int(yolo_y * h_img)
            bw, bh = int(yolo_w * w_img), int(yolo_h * h_img)
            x1 = int(cx - bw / 2)
            y1 = int(cy - bh / 2)
            
            # 画绿框
            cv2.rectangle(img, (x1, y1), (x1+bw, y1+bh), (0, 255, 0), 2)
            
            # 画红色中心十字 (检查对齐用)
            cv2.drawMarker(img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 10, 2)

            text = f"{CLASS_NAMES[class_id]} (x{expand_w})"
            # 黑色背景条
            cv2.rectangle(img, (x1, y1 - 25), (x1 + 180, y1), (0, 0, 0), -1) 
            cv2.putText(img, text, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow("Data Collector", img)
            cv2.waitKey(1)

    def start(self):
        while True:
            print("[*] Waiting for Game Connection...")
            try:
                self.conn, addr = self.sock.accept()
                print(f"[*] Connected: {addr}")
                self.process_data()
            except KeyboardInterrupt:
                raise
            except Exception as e:
                print(f"[!] Connection Error: {e}")

if __name__ == "__main__":
    collector = DataCollector()
    try:
        collector.start()
    except KeyboardInterrupt:
        print("\n[*] Stopped.")