import torch
from ultralytics import YOLO

def main():
    # 1. Hardware Check
    device = '0' if torch.cuda.is_available() else 'cpu'
    if device == '0':
        print(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ Warning: GPU not detected. Using CPU.")

    # 2. Load the Model 
    # (If 'yolov8s.pt' isn't on your PC, it will automatically download it right now)
    print("Loading model...")
    model = YOLO('yolo26n.pt')

    # 3. Start Training
    print("🚀 Starting training process for 100 epochs...")
    try:
        results = model.train(
            data='data.yaml',       
            epochs=80,             # Increased to 100 as requested
            imgsz=640,              
            batch=16,               # Safely uses your RTX 3080 VRAM without overloading
            device=device,          
            project='Pothole_Model',
            name='run_1',
            save=True,              # Ensures the model weights are saved
            plots=True              # Generates charts of your accuracy
        )
        print("✅ Training complete!")
        print("Your absolute BEST model was automatically saved at 'Pothole_Model/run_1/weights/best.pt'")
    except Exception as e:
        print(f"❌ An error occurred during training: {e}")

if __name__ == '__main__':
    main()