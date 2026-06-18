import os
import random
import string
import math
from PIL import Image, ImageDraw, ImageFont

# --- CONFIGURAÇÕES DO DATASET ---
OUTPUT_DIR = "dataset_captcha_v3"  # <--- Nova pasta para não misturar
SUBDIRS = ["train/images", "train/labels", "val/images", "val/labels"]
CHAR_SET = string.ascii_lowercase + string.digits
CLASSES = {char: idx for idx, char in enumerate(CHAR_SET)}

IMG_WIDTH = 250
IMG_HEIGHT = 100

for subdir in SUBDIRS:
    os.makedirs(os.path.join(OUTPUT_DIR, subdir), exist_ok=True)

# Lista de fontes (Se tiver apenas a arial.ttf tudo bem, mas se puder colocar outras ajuda muito)
FONTS_LIST = ["arial.ttf"] 

def apply_wave_distortion(image):
    """ Aplica uma distorção senoidal na imagem para ondular as letras """
    img_distorted = Image.new("RGB", (IMG_WIDTH, IMG_HEIGHT), (255, 255, 255))
    pixels_in = image.load()
    pixels_out = img_distorted.load()

    amplitude_x = random.uniform(2.0, 4.0)
    period_x = random.uniform(20.0, 40.0)
    amplitude_y = random.uniform(3.0, 5.0)
    period_y = random.uniform(30.0, 50.0)

    for x in range(IMG_WIDTH):
        for y in range(IMG_HEIGHT):
            new_x = x + int(amplitude_x * math.sin(y / period_x))
            new_y = y + int(amplitude_y * math.sin(x / period_y))
            if 0 <= new_x < IMG_WIDTH and 0 <= new_y < IMG_HEIGHT:
                pixels_out[x, y] = pixels_in[new_x, new_y]
            else:
                pixels_out[x, y] = (255, 255, 255)
    return img_distorted

def generate_overlap_captcha(image_id, split="train"):
    """ GERA UM CAPTCHA COM LETRAS COLADAS/SOBREPOSTAS DE PROPÓSITO """
    length = 6
    text = "".join(random.choices(CHAR_SET, k=length))
    
    img = Image.new("RGB", (IMG_WIDTH, IMG_HEIGHT), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    
    font_path = random.choice(FONTS_LIST)
    font_size = random.randint(42, 46)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except IOError:
        font = ImageFont.load_default()

    yolo_labels = []
    
    # === PULO DO GATO: Letras coladas ===
    start_x = random.randint(10, 20)
    overlap_bias = random.uniform(5.0, 9.0)  # Força as caixas a entrarem uma na outra
    total_text_width = 0
    
    for i, char in enumerate(text):
        char_color = random.randint(60, 95)
        
        # O X de cada letra depende do tamanho da anterior MENOS o overlap (colagem)
        x = start_x + total_text_width - (i * overlap_bias) + random.randint(-2, 2)
        y = random.randint(20, 32)
        
        draw.text((x, y), char, font=font, fill=(char_color, char_color, char_color))
        
        bbox = draw.textbbox((x, y), char, font=font)
        box_w = (bbox[2] - bbox[0]) + 4
        box_h = (bbox[3] - bbox[1]) + 4
        
        total_text_width += (bbox[2] - bbox[0])
        
        box_x_center = bbox[0] + box_w / 2
        box_y_center = bbox[1] + box_h / 2
        
        yolo_x = box_x_center / IMG_WIDTH
        yolo_y = box_y_center / IMG_HEIGHT
        yolo_w = box_w / IMG_WIDTH
        yolo_h = box_h / IMG_HEIGHT
        
        yolo_labels.append(f"{CLASSES[char]} {yolo_x:.6f} {yolo_y:.6f} {yolo_w:.6f} {yolo_h:.6f}")

    # Aplica distorção e ruídos por cima
    img = apply_wave_distortion(img)
    draw = ImageDraw.Draw(img)

    # Linhas curvas
    for _ in range(random.randint(1, 2)):
        points = []
        amp, freq, y_bias = random.randint(10, 20), random.uniform(0.02, 0.05), random.randint(20, 80)
        for x in range(0, IMG_WIDTH, 5):
            y = int(amp * math.sin(x * freq) + y_bias)
            points.append((x, y))
        draw.line(points, fill=(100, 100, 100), width=random.randint(1, 2))

    # Linhas retas agressivas
    for _ in range(random.randint(2, 4)):
        draw.line([(random.randint(0, IMG_WIDTH), random.randint(0, IMG_HEIGHT)), 
                   (random.randint(0, IMG_WIDTH), random.randint(0, IMG_HEIGHT))], 
                  fill=(80, 80, 80), width=random.randint(2, 3))
        
    # Pontos
    for _ in range(random.randint(100, 200)):
        draw.point((random.randint(0, IMG_WIDTH - 1), random.randint(0, IMG_HEIGHT - 1)), fill=(120, 120, 120))

    # Salva os arquivos na nova pasta v3
    img.save(os.path.join(OUTPUT_DIR, split, "images", f"captcha_{image_id}.png"))
    with open(os.path.join(OUTPUT_DIR, split, "labels", f"captcha_{image_id}.txt"), "w") as f:
        f.write("\n".join(yolo_labels))

# Gerar
print("Gerando novo dataset v3...")
for i in range(30000): generate_overlap_captcha(i, "train")
for i in range(6000): generate_overlap_captcha(i, "val")
print("Pronto! Pasta 'dataset_captcha_v3' criada.")