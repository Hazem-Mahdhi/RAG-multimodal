"""Generate and save ColPali embeddings for the images in data/images."""

import os

import torch
from src.colpali import load_colpali_model, embedding_image
from src.config import EMBEDDINGS_DIR, IMAGES_DIR, MODEL_COLPALI_NAME, embedding_file

MODEL_NAME = MODEL_COLPALI_NAME

def main():
    index_file = embedding_file(MODEL_NAME)
    image_path = IMAGES_DIR
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    model, processor = load_colpali_model(MODEL_NAME)

    try:
        image_paths = sorted(
            str(path)
            for path in image_path.iterdir()
            if path.suffix.lower() == ".png"
        )
    except Exception as e:
        print(f"Erreur lors de la lecture des images : {e}")
        image_paths = []

    print(f"Found {len(image_paths)} images for embedding.")
    print("Embedding en cours...")

    embeddings = embedding_image(model, processor, image_paths, batch_size=8)
    torch.save({"embeddings": embeddings, "paths": image_paths}, index_file)
    print(f"Saved embeddings to {index_file}")


if __name__ == "__main__":
    main()