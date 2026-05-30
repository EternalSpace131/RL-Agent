import torch
import cv2
import numpy as np

def load_yolo_model(weight_path, device="cpu"):
    """
    加载 YOLO 模型
    """
    model = torch.hub.load("ultralytics/yolov5", "custom", path=weight_path, force_reload=True)
    model.to(device)
    model.eval()
    return model

def predict_yolo_state(model, image, device="cpu"):
    """
    使用 YOLO 模型预测 boss 状态
    输入:
        model: load_yolo_model 返回的模型
        image: np.array, BGR 图片 (OpenCV)
    输出:
        class_id: int, 0~7 的 boss_state
    """
    # BGR -> RGB
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = model([img], size=640)

    # 取预测结果
    pred = results.pred[0]  # [num_boxes, 6] => x1,y1,x2,y2,conf,class
    if len(pred) == 0:
        return -1  
    # 取置信度最高的框
    top_idx = torch.argmax(pred[:, 4])
    class_id = int(pred[top_idx, 5].item())
    return class_id
