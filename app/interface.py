"""Run the Streamlit chat interface for the multimodal RAG system."""

import streamlit as st
import torch
from src.colpali import load_colpali_model, get_colpali_scores, best_colpali_scores, prompt_colpali
from src.providers import create_provider
from src.config import (
    MODEL_COLPALI_NAME,
    embedding_file,
)

st.set_page_config(
    page_title="Multimodal RAG Demo",
    layout="wide",
)

DOCUMENTATION_PATH = embedding_file(MODEL_COLPALI_NAME)

@st.cache_resource
def load_resources():
    """Load the configured LLM, embeddings, and ColPali model once."""
    data = torch.load(DOCUMENTATION_PATH)
    embeddings = data["embeddings"]
    paths = data["paths"]
    llm = create_provider()
    model, processor = load_colpali_model(MODEL_COLPALI_NAME)
    return llm, embeddings, paths, model, processor

if 'messages' not in st.session_state:
    st.session_state.messages = []

titre, image = st.columns([7, 1])
with titre:
    st.title("Multimodal RAG Demo")
st.markdown("---")

llm, embeddings, image_paths, model, processor = load_resources()

st.subheader("Chat Bot")

# Affiche les messages de l'historique
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Répone aux entrées utilisateur
if prompt := st.chat_input("Demandez quelque chose au bot..."):
    # Ajouter le message utilisateur à l'historique
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Réflextion..."):            
            scores = get_colpali_scores(model, processor, [prompt], embeddings)
            print(scores)
            
            best_images, best_scores = best_colpali_scores(scores, image_paths, 7, 0.77)
            print(best_images)

            with st.expander("🔍 Voir les documents trouvés"):
                for i in range(0,len(best_images),3):
                    cosl = st.columns(3)
                    for j in range(3):
                        if i+j < len(best_images):
                            with cosl[j]:
                                st.image(best_images[i+j], caption=f"Score: {best_scores[i+j]:.4f}", use_column_width=True)
            
            if best_images:
                messages = prompt_colpali(prompt, best_images)
                response = llm.generate(messages)
            else:
                response = "Je n'ai pas trouvé d'information pertinente dans les documents."
            st.session_state.messages.append({"role": "assistant", "content": response})
        st.markdown(st.session_state.messages[-1]["content"])            