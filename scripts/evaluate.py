"""Run the RAG evaluation dataset and save generated answers to CSV."""

from src.colpali import load_colpali_model, get_colpali_scores, best_colpali_scores, prompt_colpali
from src.providers import create_provider
import csv, torch
from src.config import (
    MODEL_COLPALI_NAME,
    LLM_MODEL,
    RESULTS_DIR,
    TEST_DATASET_PATH,
    embedding_file,
)

DOCUMENTATION_PATH = embedding_file(MODEL_COLPALI_NAME)
FILE = TEST_DATASET_PATH
OUTPUT_FILE_TEST = RESULTS_DIR / f"Test_Colpali_{MODEL_COLPALI_NAME.split('/')[-1]}_{LLM_MODEL}.csv"

def load_resources(documentation_path, model_colpali_name):
    """Load the configured LLM, embeddings, and ColPali model."""
    data = torch.load(documentation_path)
    embeddings = data["embeddings"]
    paths = data["paths"]
    model, processor = load_colpali_model(model_colpali_name)
    llm = create_provider()
    return llm, embeddings, paths, model, processor

def generate_response(question, embeddings, image_paths, model, processor, llm, k_image, seuil):
    scores = get_colpali_scores(model, processor, [question], embeddings)
    best_images, best_scores = best_colpali_scores(scores, image_paths, k_image, seuil)
    messages = prompt_colpali(question, best_images)
    response = llm.generate(messages)
    return question, response, best_images

def save_csv(prompt, ground_truth, response, best_images, filename):
    "Ecrit la réponse et les meilleurs images dans la ligne du prompt"
    images_to_save = list(best_images)
    while len(images_to_save) < 8:
        images_to_save.append("")

    with open(filename, 'a', encoding='utf-8') as f:
        writer = csv.writer(f)
        row = [
            str(prompt),
            str(ground_truth),
            str(response),
            *images_to_save
        ]
        writer.writerow(row)
        f.flush()

if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    llm, embeddings, image_paths, model, processor = load_resources(
        documentation_path=DOCUMENTATION_PATH,
        model_colpali_name=MODEL_COLPALI_NAME,
    )

    with open(FILE, 'r', encoding='utf-8') as f:
        reader = list(csv.reader(f, delimiter=','))
        header = reader[0]
        rows = reader[1:]

    with open(OUTPUT_FILE_TEST, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter=',')
        new_header = header + ["Response_RAG", *[f"Image_{i+1}" for i in range(8)]]
        writer.writerow(new_header)

        f.flush()

        for i,row in enumerate(rows):
            question = row[0]
            ground_truth = row[1]


            print(f"Traitement {i+1}/{len(rows)}")

            prompt, response_rag, best_images = generate_response(
                question, embeddings, image_paths, model, processor, llm, 8, 0.75
            )

            save_csv(prompt, ground_truth, response_rag, best_images, OUTPUT_FILE_TEST)
    print(f"Évaluation terminée. Résultats enregistrés dans {OUTPUT_FILE_TEST}")
    