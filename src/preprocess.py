import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

IMG_SIZE = 256

def preprocess(img_path, mask_path):
    # Load grayscale (B-mode)
    img = cv2.imread(img_path, 0)
    mask = cv2.imread(mask_path, 0)

    # Resize
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))

    # 🧠 Denoising (important for ultrasound)
    img = cv2.medianBlur(img, 5)

    # Normalize
    img = img / 255.0

    # Binary mask
    mask = (mask > 127).astype(np.float32)

    return img, mask


def prepare_data(img_dir, mask_dir, save_dir):
    images = sorted(os.listdir(img_dir))

    train, test = train_test_split(images, test_size=0.2)
    train, val = train_test_split(train, test_size=0.1)

    splits = {"train": train, "val": val, "test": test}

    for split in splits:
        os.makedirs(f"{save_dir}/{split}/images", exist_ok=True)
        os.makedirs(f"{save_dir}/{split}/masks", exist_ok=True)

        for name in splits[split]:
            img, mask = preprocess(f"{img_dir}/{name}", f"{mask_dir}/{name}")

            cv2.imwrite(f"{save_dir}/{split}/images/{name}", img*255)
            cv2.imwrite(f"{save_dir}/{split}/masks/{name}", mask*255)


# RUN THIS
prepare_data("data/raw/cca/images", "data/raw/cca/masks", "data/processed/cca")