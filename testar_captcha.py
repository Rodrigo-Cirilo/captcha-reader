import cv2
from ultralytics import YOLO

# 1. Carrega o modelo com os pesos que você acabou de treinar
model = YOLO("runs/detect/train2/weights/best.pt")

# 2. Define o caminho da imagem que você quer testar
# Pode ser uma imagem real ou uma das geradas na pasta 'val/images'
imagem_caminho = "captcha_teste1.jpg" 

# 3. Executa a predição (conf=0.5 ignora detecções fantasmas com menos de 50% de certeza)
results = model.predict(source=imagem_caminho, conf=0.5, verbose=False)

# Lista para guardar as letras encontradas e suas posições no eixo X
caracteres_detectados = []

# 4. Processa os resultados encontrados pelo YOLO
for result in results:
    boxes = result.boxes
    for box in boxes:
        # Pega a classe id (ex: 0, 1, 2...) e converte para o nome (ex: 'a', '7', 's')
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        
        # Pega as coordenadas da caixa: [x_min, y_min, x_max, y_max]
        coords = box.xyxy[0].tolist()
        x_min = coords[0] # A posição onde a letra começa na esquerda
        
        # Guarda a letra e a posição X dela
        caracteres_detectados.append({"letra": label, "x_pos": x_min})

# --- O PULO DO GATO ---
# O YOLO pode detectar as letras fora de ordem. 
# Para ler o CAPTCHA corretamente, ordenamos a lista com base na posição X (da esquerda para a direita).
caracteres_detectados.sort(key=lambda c: c["x_pos"])

# Junta todas as letras na string final
captcha_final = "".join([c["letra"] for c in caracteres_detectados])

print("\n" + "="*30)
print(f" TEXTO DO CAPTCHA DETECTADO: {captcha_final.upper()}")
print("="*30 + "\n")

# Opcional: Se quiser que o YOLO salve uma imagem mostrando os quadradinhos desenhados nas letras:
results[0].save(filename="resultado_visual.png")
print("Imagem com as marcações salva como 'resultado_visual.png'")