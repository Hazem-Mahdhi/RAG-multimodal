"""Evaluate generated RAG answers with an LLM judge and save CSV results."""

import csv, re, json
from src.providers import create_provider
from src.utils import build_image_messages
from src.config import LLM_MODEL, MODEL_COLPALI_NAME, RESULTS_DIR
from src.config import result_file

FILE = result_file(
    f"Test_Colpali_{MODEL_COLPALI_NAME.split('/')[-1]}_{LLM_MODEL}"
)
OUTPUT_FILE_JUDGE = result_file(
    f"llm_judge_Test_Colpali_{MODEL_COLPALI_NAME.split('/')[-1]}_{LLM_MODEL}"
)

def prompt_judge(question, contexte, response_rag, ground_truth):
    prompt = f"""<|im_start|>system
    Tu es un juge expert en évaluation de systèmes RAG. Ton rôle est d'analyser la qualité de la récupération et de la génération à partir des données fournies.

    <evaluation_protocol>
    1. PERTINENCE DU CONTEXTE (Context Relevance) :
    - Évalue si les documents fournis dans <context> contiennent réellement les informations nécessaires pour répondre à la <question>.
    - Score : 1.0 (Réponse présente) à 0.0 (Contexte totalement inutile).

    2. FIDÉLITÉ (Faithfulness) : 
    - La <rag_answer> est-elle strictement basée sur le <context> ? 
    - Sanctionne toute connaissance externe ou hallucination non présente dans les documents.
    - Score : 1.0 (Strictement fidèle) à 0.0 (Hallucination complète).

    3. EXACTITUDE (Correctness) : 
    - Compare la <rag_answer> à la <ground_truth>.
    - Évalue la précision sémantique et l'absence de contresens.
    - Score : 1.0 (Exact) à 0.0 (Faux ou incomplet).
    </evaluation_protocol>

    <input_data>
        <question>{question}</question>
        <rag_answer>{response_rag}</rag_answer>
        <ground_truth>{ground_truth}</ground_truth>
        <context>{"".join([f'<image>{img}</image>' for img in contexte])}</context>
    </input_data>

    ### INSTRUCTIONS DE SORTIE
    Réponds UNIQUEMENT avec un objet JSON valide. Ne fournis aucune introduction ni conclusion.

    ```json
    {{
        "context_relevance": {{
            "score": float,
            "reason": "Analyse de l'utilité des documents récupérés"
        }},
        "faithfulness": {{
            "score": float,
            "reason": "Analyse du respect strict du contexte"
        }},
        "correctness": {{
            "score": float,
            "reason": "Analyse de la conformité avec la vérité terrain"
        }},
        "overall_status": "FAIL/PASS"
    }}
    """
    messages = build_image_messages(prompt, contexte)
    return create_provider().generate(messages)

def extract_json_from_response(response_text): 
    try:
        response_text = response_text.replace("```json", "").replace("```", "").strip()
        # Recherche d'un bloc JSON entre accolades
        match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if match:
            json_str = match.group(0)
            return json.loads(json_str)
    except Exception as e:
        print(f"Erreur de parsing JSON : {e}")
        return None

    return None

if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(FILE, 'r', encoding='utf-8') as f:
        reader = list(csv.reader(f, delimiter=','))
        header = reader[0]
        rows = reader[1:]

    with open(OUTPUT_FILE_JUDGE, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter=',')
        new_header = header[:3] + ["context_relevance_score", "context_relevance_reason", "faithfulness_score", "faithfulness_reason", "correctness_score", "correctness_reason", "overall_status"]
        writer.writerow(new_header)

        f.flush()

        for i,row in enumerate(rows):
            question = row[0]
            ground_truth = row[1]
            response_rag = row[2]
            best_images = row[3:]
            best_images = [img for img in best_images if img.strip() != ""]

            print(f"Traitement {i+1}/{len(rows)}")

            evaluation = prompt_judge(
                question,
                best_images,
                response_rag,
                ground_truth
            )

            eval_json = extract_json_from_response(evaluation)
            
            if eval_json:
                row_to_write = [
                    str(question),
                    str(ground_truth),
                    str(response_rag),
                    # *best_images,
                    str(eval_json.get("context_relevance", {}).get("score", 0.0)),
                    str(eval_json.get("context_relevance", {}).get("reason", "N/A")),
                    str(eval_json.get("faithfulness", {}).get("score", 0.0)),
                    str(eval_json.get("faithfulness", {}).get("reason", "N/A")),
                    str(eval_json.get("correctness", {}).get("score", 0.0)),
                    str(eval_json.get("correctness", {}).get("reason", "N/A")),
                    str(eval_json.get("overall_status", "ERROR"))
                ]
            else:
                row_to_write = [
                    str(question),
                    str(ground_truth),
                    str(response_rag),
                    # *best_images_b64,
                    -1, evaluation, 
                    -1, "JSON PARSING ERROR", 
                    -1, "JSON PARSING ERROR", 
                    "FAIL"
                ]
                print(f"Erreur de parsing JSON pour la question {i+1}")

            writer.writerow(row_to_write)
            f.flush()
    print(f"Évaluation terminée. Résultats enregistrés dans {OUTPUT_FILE_JUDGE}")