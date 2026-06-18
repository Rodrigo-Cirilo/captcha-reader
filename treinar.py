from ultralytics import YOLO

# Carrega o modelo de detecção limpo
model = YOLO("yolov8n.pt")

# Executa o treino otimizado para os 24GB de VRAM e 235GB de RAM
model.train(
    data="data.yaml",     
    epochs=20,            
    imgsz=250,            
    device=0,             # Usa a GPU da Oracle via CUDA
    batch=128,            # 128 vai rodar liso e folgado nos 24GB de VRAM
    workers=8,            
    cache=True            # O segredo de usar seus 235GB de RAM: joga o dataset inteiro na memória
)