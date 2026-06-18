import os
import random
import string
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# --- CONFIGURAÇÕES DO DATASET ---
OUTPUT_DIR = "dataset_captcha_v2"
SUBDIRS = ["train/images", "train/labels", "val/images", "val/labels"]
CHAR_SET = string.ascii_lowercase + string.digits
CLASSES = {char: idx for idx, char in enumerate(CHAR_SET)}

IMG_WIDTH = 250
IMG_HEIGHT = 100

for subdir in SUBDIRS:
    os.makedirs(os.path.join(OUTPUT_DIR, subdir), exist_ok=True)

# DICA: Baixe arquivos .ttf diferentes (Arial, Times New Roman, Georgia, Courier) 
# e coloque em uma lista para o YOLO aprender múltiplos designs de letras!
FONTS_LIST = ["arial.ttf"] 

def apply_wave_distortion(image):
    """ Aplica uma distorção senoidal na imagem para ondular as letras """
    img_distorted = Image.new("RGB", (IMG_WIDTH, IMG_HEIGHT), (255, 255, 255))
    pixels_in = image.load()
    pixels_out = img_distorted.load()

    # Parâmetros da onda (frequência e amplitude)
    amplitude_x = random.uniform(2.0, 4.0)
    period_x = random.uniform(20.0, 40.0)
    amplitude_y = random.uniform(3.0, 5.0)
    period_y = random.uniform(30.0, 50.0)

    for x in range(IMG_WIDTH):
        for y in range(IMG_HEIGHT):
            # Calcula o deslocamento matemático dos pixels
            new_x = x + int(amplitude_x * math.sin(y / period_x))
            new_y = y + int(amplitude_y * math.sin(x / period_y))
            
            # Copia o pixel se estiver dentro das bordas
            if 0 <= new_x < IMG_WIDTH and 0 <= new_y < IMG_HEIGHT:
                pixels_out[x, y] = pixels_in[new_x, new_y]
            else:
                pixels_out[x, y] = (255, 255, 255)
    return img_distorted

def generate_hard_captcha(image_id, split="train"):
    text = "".join(random.choices(CHAR_SET, k=6))
    
    # Criar imagem base vazia
    img = Image.new("RGB", (IMG_WIDTH, IMG_HEIGHT), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    
    # Seleciona uma fonte aleatória da sua lista
    font_path = random.choice(FONTS_LIST)
    font_size = random.randint(40, 46)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except IOError:
        font = ImageFont.load_default()

    yolo_labels = []
    start_x = random.randint(15, 25)
    spacing = (IMG_WIDTH - start_x - 25) / 6

    # 1. Desenha as letras na imagem base e calcula caixas
    for i, char in enumerate(text):
        x = start_x + (i * spacing) + random.randint(-3, 3)
        y = random.randint(22, 32)
        
        char_color = random.randint(60, 95)
        draw.text((x, y), char, font=font, fill=(char_color, char_color, char_color))
        
        # Bounding box original
        bbox = draw.textbbox((x, y), char, font=font)
        box_w = (bbox[2] - bbox[0]) + 6 # Adiciona margem extra para compensar a distorção posterior
        box_h = (bbox[3] - bbox[1]) + 6
        box_x_center = bbox[0] + box_w / 2
        box_y_center = bbox[1] + box_h / 2
        
        yolo_x = box_x_center / IMG_WIDTH
        yolo_y = box_y_center / IMG_HEIGHT
        yolo_w = box_w / IMG_WIDTH
        yolo_h = box_h / IMG_HEIGHT
        
        yolo_labels.append(f"{CLASSES[char]} {yolo_x:.6f} {yolo_y:.6f} {yolo_w:.6f} {yolo_h:.6f}")

    # 2. Aplica a ondulação agressiva nas letras
    img = apply_wave_distortion(img)
    
    # Criar novo objeto de desenho pós-distorção para injetar as linhas de interferência por cima
    draw = ImageDraw.Draw(img)

    # 3. Adicionar as linhas curvas senoidais ao fundo (idênticas às da sua imagem)
    for _ in range(random.randint(1, 2)):
        points = []
        amp = random.randint(10, 20)
        freq = random.uniform(0.02, 0.05)
        y_bias = random.randint(20, 80)
        for x in range(0, IMG_WIDTH, 5):
            y = int(amp * math.sin(x * freq) + y_bias)
            points.append((x, y))
        draw.line(points, fill=(100, 100, 100), width=random.randint(1, 2))

    # 4. Adicionar linhas retas pretas cruzadas bem agressivas
    for _ in range(random.randint(2, 4)):
        draw.line([(random.randint(0, IMG_WIDTH), random.randint(0, IMG_HEIGHT)), 
                   (random.randint(0, IMG_WIDTH), random.randint(0, IMG_HEIGHT))], 
                  fill=(80, 80, 80), width=random.randint(2, 3))
        
    # 5. Adicionar ruído de pontos e cruzes pequenas dispersas
    for _ in range(random.randint(100, 200)):
        px, py = random.randint(0, IMG_WIDTH - 1), random.randint(0, IMG_HEIGHT - 1)
        draw.point((px, py), fill=(120, 120, 120))

    # Guardar arquivos
    img.save(os.path.join(OUTPUT_DIR, split, "images", f"captcha_{image_id}.png"))
    with open(os.path.join(OUTPUT_DIR, split, "labels", f"captcha_{image_id}.txt"), "w") as f:
        f.write("\n".join(yolo_labels))

# Gerar Dataset
for i in range(2000): generate_hard_captcha(i, "train")
for i in range(400): generate_hard_captcha(i, "val")
print("Dataset estilo real gerado com sucesso!")