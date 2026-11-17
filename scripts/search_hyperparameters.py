"""Evaluate retrieval k and threshold combinations with the LLM judge."""

from scripts.evaluate import load_resources
from src.colpali import get_colpali_scores, best_colpali_scores, prompt_colpali
from src.evaluation.judge import prompt_judge, extract_json_from_response
from src.config import (
    MODEL_COLPALI_NAME,
    LLM_MODEL,
    RESULTS_DIR,
    TEST_DATASET_PATH,
    embedding_file,
)
import csv, time, torch

DOCUMENTATION_PATH = embedding_file(MODEL_COLPALI_NAME)
FILE = TEST_DATASET_PATH
FOLDER_BILAN = RESULTS_DIR / "test_seuil"
FILE_BILAN_PATH = FOLDER_BILAN / "Bilan_seuil.csv"


k = [4,6,7] 
threshold = [0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.82, 0.86, 0.90, 0.97]

def generate_response(question, embeddings, image_paths, model, processor, llm, k_image, seuil):
    t0 = time.time()
    scores = get_colpali_scores(model, processor, [question], embeddings)
    best_images, best_scores = best_colpali_scores(scores, image_paths, k_image, seuil)
    t1 = time.time()
    messages = prompt_colpali(question, best_images)
    t2 = time.time()
    response = llm.generate(messages)
    t3 = time.time()
    return question, response, best_images, t1 - t0, t3 - t2

if __name__ == "__main__":
    FOLDER_BILAN.mkdir(parents=True, exist_ok=True)
    llm, embeddings, image_paths, model, processor = load_resources(
        documentation_path=DOCUMENTATION_PATH,
        model_colpali_name=MODEL_COLPALI_NAME,
    )

    with open(FILE, 'r', encoding='utf-8') as f:
        reader = list(csv.reader(f, delimiter=','))
        header = reader[0]
        rows = reader[1:]

    with open(FILE_BILAN_PATH, 'w', encoding='utf-8', newline='') as f_bilan:
        writer_bilan = csv.writer(f_bilan)
        bilan_header = ["k", "threshold", "Avg_Context", "Avg_Faithfulness", "Avg_Correctness", "final_score", "Avg_colpali_time", "Avg_LLM_time"]
        writer_bilan.writerow(bilan_header)

    total_config = len(k) * len(threshold)
    current_config = 0

    for k_img in k:
        for thresh in threshold:
            current_config += 1
            print(f"Configuration {current_config}/{total_config}: k={k_img}, seuil={thresh}")
            OUTPUT_FILE_TEST = FOLDER_BILAN / f"k_{k_img}_thresh_{thresh}.csv"

            with open(OUTPUT_FILE_TEST, 'w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                new_header = header + ["Response_RAG", *[f"Image_{i+1}" for i in range(k_img)]] + ["context_relevance_score", "context_relevance_reason", "faithfulness_score", "faithfulness_reason", "correctness_score", "correctness_reason", "overall_status", "colpali_time", "llm_time"]
                writer.writerow(new_header)

                f.flush()

                score_context = []
                score_faithfulness = []
                score_correctness = []
                score_final = []
                score_colpali_time = []
                score_llm_time = []
                error_flag = False

                for i,row in enumerate(rows):
                    question = row[0]
                    ground_truth = row[1]

                    print(f"Traitement {i+1}/{len(rows)}")
                    
                    best_images = []
                    try:
                        prompt, response_rag, best_images, colpali_time, llm_time = generate_response(question,embeddings, image_paths, model, processor, llm, k_img, thresh)
                        time.sleep(1)  # Petite pause pour éviter de surcharger le serveur
                        evaluation = prompt_judge(
                            question,
                            best_images,
                            response_rag,
                            ground_truth
                        )
                        eval_json = extract_json_from_response(evaluation)

                        best_images = list(best_images)
                        while len(best_images) < k_img:
                            best_images.append("")

                        if eval_json:
                            s_c = float(eval_json.get("context_relevance", {}).get("score", 0.0))
                            s_f = float(eval_json.get("faithfulness", {}).get("score", 0.0))
                            s_cor = float(eval_json.get("correctness", {}).get("score", 0.0))
                            if s_f >= 0.8 and s_cor >= 0.8:
                                s_final = 1.0
                            else:
                                s_final = 0.0

                            score_context.append(s_c)
                            score_faithfulness.append(s_f)
                            score_correctness.append(s_cor)
                            score_final.append(s_final)
                            score_colpali_time.append(colpali_time)
                            score_llm_time.append(llm_time)

                            row_to_write = [
                                str(question),
                                str(ground_truth),
                                str(response_rag),
                                *best_images,
                                str(eval_json.get("context_relevance", {}).get("score", 0.0)),
                                str(eval_json.get("context_relevance", {}).get("reason", "N/A")),
                                str(eval_json.get("faithfulness", {}).get("score", 0.0)),
                                str(eval_json.get("faithfulness", {}).get("reason", "N/A")),
                                str(eval_json.get("correctness", {}).get("score", 0.0)),
                                str(eval_json.get("correctness", {}).get("reason", "N/A")),
                                str(eval_json.get("overall_status", "ERROR")),
                                colpali_time,
                                llm_time
                            ]
                        else:
                            print(f"Erreur d'évaluation pour la question {i+1}")
                            error_flag = True
                            row_to_write = [
                                str(question),
                                str(ground_truth),
                                str(response_rag),
                                *best_images,
                                -1, evaluation, 
                                -1, "JSON PARSING ERROR", 
                                -1, "JSON PARSING ERROR", 
                                "FAIL",
                                colpali_time, 
                                llm_time
                            ]
                        writer.writerow(row_to_write)
                        f.flush()
                    except Exception as e:
                        print(f"Erreur lors du traitement de la question {i+1}: {e}")
                        error_flag = True
                        writer.writerow([
                            str(question),
                            str(ground_truth),
                            "ERROR DURING RESPONSE GENERATION",
                            *[""] * k_img,
                            -1, "ERROR DURING RESPONSE GENERATION",
                            -1, "ERROR DURING RESPONSE GENERATION",
                            -1, "ERROR DURING RESPONSE GENERATION",
                            "FAIL",
                            -1,
                            -1
                        ])
                        f.flush()


            with open(FILE_BILAN_PATH, 'a', encoding='utf-8', newline='') as f_bilan:
                writer_bilan = csv.writer(f_bilan)
                if not error_flag and len(score_context) > 0:
                    nb = len(score_context)

                    avg_context = sum(score_context) / nb
                    avg_faithfulness = sum(score_faithfulness) / nb
                    avg_correctness = sum(score_correctness) / nb
                    avg_colpali_time = sum(score_colpali_time) / nb
                    avg_llm_time = sum(score_llm_time) / nb
                    avg_final_score = sum(score_final) / nb

                    writer_bilan.writerow([k_img, thresh, avg_context, avg_faithfulness, avg_correctness, avg_final_score, avg_colpali_time, avg_llm_time])
                else:
                    writer_bilan.writerow([k_img, thresh, "ERROR", "ERROR", "ERROR", "ERROR", "ERROR", "ERROR"])
            print(f"Évaluation terminée. Résultats enregistrés dans {OUTPUT_FILE_TEST}")