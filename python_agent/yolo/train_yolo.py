from ultralytics import YOLO

def train():
    model = YOLO('HollowKnightAI/hornet_v1_run/weights/last.pt') 

    results = model.train(
        resume=True,          
        
        data='hornet.yaml',
        epochs=100,
        imgsz=640,
        batch=32,
        device=0,
        workers=0,            
        project='HollowKnightAI',
        name='hornet_v1_run',
        exist_ok=True,
        amp=False,           
        close_mosaic=10,
    )

if __name__ == '__main__':
    train()