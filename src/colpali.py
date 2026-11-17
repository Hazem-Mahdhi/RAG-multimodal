"""Load ColPali models, compute embeddings, retrieve images, and build prompts."""

import torch 
from PIL import Image
from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
from transformers import AutoModel, AutoProcessor
from .utils import build_image_messages
import torch.nn.functional as F

def load_colpali_model(model_name):
    """Load ColPali on CUDA when available and otherwise fall back to CPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Loading ColPali on {device} with {dtype}.")

    if "colqwen2.5" in model_name.lower():
        model = ColQwen2_5.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device,
        ).eval()
        processor = ColQwen2_5_Processor.from_pretrained(model_name)
    elif "colqwen3" in model_name.lower():
        model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=dtype,
            attn_implementation="eager",
            trust_remote_code=True,
            device_map=device,
        ).eval()
        processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True,
            max_num_visual_tokens=1280,
            )
    # try:
    #     model = torch.compile(model)
    # except Exception as e:
    #     print(f"Compilation échouée : {e}")

    return model, processor

def embedding_image(model,processor, image_paths, batch_size=4):
    """Calcule les embeddings images par paquets pour économiser la RAM."""
    embedding_list = []
    with torch.no_grad():
        for i in range(0, len(image_paths), batch_size):
            # On traite les images par paquets
            batch_paths = image_paths[i:i+batch_size]
            batch_images = [Image.open(path).convert("RGB") for path in batch_paths]
            
            if "colqwen2.5" in model.__class__.__name__.lower():
                batch_processed = processor.process_images(batch_images).to(model.device)
                batch_embeddings = model(**batch_processed)
            elif "colqwen3" in model.__class__.__name__.lower():
                batch_processed = processor(images=batch_images, text=None, return_tensors="pt").to(model.device)
                output = model(**batch_processed)
                # Extraction sécurisée
                if hasattr(output, "last_hidden_state"):
                    batch_embeddings = output.last_hidden_state
                elif hasattr(output, "embeddings"):
                    batch_embeddings = output.embeddings
                else:
                    batch_embeddings = output[0] if isinstance(output, tuple) else output
            
            embedding_list.extend([t.cpu() for t in batch_embeddings])

            del batch_images
            del batch_processed
            del batch_embeddings
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return embedding_list

def get_colpali_scores(model, processor, queries, image_embedding_list):
    """Calcule les scores entre une requête et une liste d'embeddings images.""" 
    with torch.no_grad():
        if "colqwen2.5" in model.__class__.__name__.lower():
            batch_queries = processor.process_queries(queries).to(model.device)
            query_embeddings = model(**batch_queries)
        elif "colqwen3" in model.__class__.__name__.lower():
            batch_queries = processor(text=queries, return_tensors="pt", padding=True).to(model.device)
            output = model(**batch_queries)
            
            # Extraction sécurisée du tenseur (comme pour les images)
            if hasattr(output, "last_hidden_state"):
                query_embeddings = output.last_hidden_state
            elif hasattr(output, "embeddings"):
                query_embeddings = output.embeddings
            else:
                query_embeddings = output[0] if isinstance(output, tuple) else output
        
        score_list = []
        BATCH_SIZE = 64

        for i in range(0, len(image_embedding_list), BATCH_SIZE):
            batch_embeddings = image_embedding_list[i:i+BATCH_SIZE]
            batch_scores = []
            for img_emb in batch_embeddings:
                img_emb = img_emb.to(model.device)
                # Accept both (I, D) and (D,) image embeddings
                if img_emb.dim() == 1:
                    img_emb = img_emb.unsqueeze(0)
                
                q_norm = F.normalize(query_embeddings, p=2, dim=2) 
                i_norm = F.normalize(img_emb, p=2, dim=1)
                sim_matrix = q_norm @ i_norm.T 

                # 3. MaxSim : Pour chaque token de la query, on prend le max sur l'image, puis on somme
                # Résultat : (1,) -> un score unique pour cette paire (query, image)
                score = sim_matrix.max(dim=2).values.sum(dim=1)
                
                batch_scores.append(score)

            score_list.append(torch.stack(batch_scores, dim=1))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        final_scores = torch.cat(score_list, dim=1) if score_list else torch.empty((query_embeddings.size(0), 0), device=model.device)
    return final_scores

def best_colpali_scores(scores, image_paths,k_image, threshold):
    """Retourne les meilleurs images selon les scores."""
    best_images_index = torch.topk(scores, k=k_image, dim=1).indices[0].tolist() # L'image avec le score le plus élevé est en position 0
    best_images=[image_paths[best_images_index[0]]]  # On ajoute toujours la meilleure image
    best_scores = [scores[0][best_images_index[0]]]
    best_images_index = best_images_index[1:]  # On enlève la meilleure image pour le reste du traitement
    for idx in best_images_index:
        if scores[0][idx] >= (best_scores[0] * threshold):
            best_images.append(image_paths[idx])
            best_scores.append(scores[0][idx])
    return best_images, best_scores

def prompt_colpali(question, images):

    prompt_system = f"""system
    Tu es un assistant expert et rigoureux chargé d'analyser des documents visuels.
    Tu dois impérativement répondre en français.

    Directives :
    1. LOCALISATION : Identifie d'abord visuellement la zone de l'image qui contient la réponse.
    2. EXTRACTION : Recopie (transcris) le passage exact ou les chiffres visibles sur l'image qui justifient ta réponse.
    3. SYNTHÈSE : Formule ta réponse finale en français en te basant sur cette extraction.
    4. BASE-TOI UNIQUEMENT sur les images fournies. N'invente rien.
    5. CITATIONS OBLIGATOIRES : Chaque affirmation doit être immédiatement suivie de sa source entre crochets. 
    Exemple : "Le bouton de validation est vert [Image 1], alors que le bouton d'annulation est rouge [Image 2]."
    6. Si l'information est visible sur plusieurs images, cite-les toutes (ex: [Image 1, Image 3]).
    7. Si les documents ne contiennent pas la réponse exacte, réponds UNIQUEMENT : "Je suis désolé, mais les documents fournis ne contiennent pas d'informations pertinentes pour répondre à votre question."
    8. Ne mentionne pas "Image 0" ou des images non fournies.
    9. Adopte un ton professionnel, direct et sans blabla introductif.
    10. Respecte strictement le format de citation et les directives, sans dévier ni ajouter d'informations non sollicitées.
    """
    
    prompt_user = f"""user
    Question à traiter : {question}

    <context>
    {"".join([f'<image>{img}</image>' for img in images])}
    </context>

    Analyse les images fournies et réponds à la question en citant tes sources à chaque phrase.
    """
    messages = build_image_messages(prompt_user, images, system_prompt=prompt_system)
    return messages