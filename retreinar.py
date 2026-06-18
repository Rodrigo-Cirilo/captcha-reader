from ultralytics import YOLO

# Carrega o modelo que você já treinou (que achou 2 letras)
model = YOLO("runs/detect/train/weights/best.pt")

# Treina novamente usando o novo dataset v3
model.train(
    data="data.yaml",     # Aponta para o yaml que agora olha a pasta v3
    epochs=40,            
    imgsz=250,            
    device="cpu"          
)