from __future__ import annotations

import os
from typing import List

import numpy as np
import streamlit as st
from PIL import Image
from dotenv import load_dotenv
from qdrant_client import QdrantClient

from embedding import ImageEmbedder


st.set_page_config(page_title="Recherche visuelle (ResNet-50 + Qdrant)", layout="wide")
load_dotenv()


@st.cache_resource(show_spinner=False)
def get_embedder() -> ImageEmbedder:
	return ImageEmbedder()


@st.cache_resource(show_spinner=False)
def get_client(url: str, api_key: str | None) -> QdrantClient:
	return QdrantClient(url=url, api_key=api_key)


st.title("Recherche d'images similaires")

with st.sidebar:
	st.header("Configuration")
	default_url = os.getenv("QDRANT_URL", "http://localhost:6333")
	default_key = os.getenv("QDRANT_API_KEY", "")
	default_collection = os.getenv("QDRANT_COLLECTION", "clothing_images")

	qdrant_url = st.text_input("Qdrant URL", value=default_url)
	qdrant_api_key = st.text_input("Qdrant API Key", value=default_key, type="password")
	collection_name = st.text_input("Collection", value=default_collection)
	top_k = st.slider("Top K", min_value=1, max_value=30, value=8)

embedder = get_embedder()
client = get_client(qdrant_url, qdrant_api_key or None)

uploaded = st.file_uploader("Uploader une image", type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded is not None:
	image = Image.open(uploaded).convert("RGB")
	st.subheader("Image requête")
	st.image(image, width=350)

	with st.spinner("Calcul de l'embedding et recherche..."):
		query_vec = embedder.embed_image(image)
		try:
			results = client.search(
				collection_name=collection_name,
				query_vector=query_vec.tolist(),
				limit=top_k,
				with_payload=True,
			)
		except Exception as e:
			st.error(f"Erreur pendant la recherche: {e}")
			results = []

	if results:
		st.subheader("Résultats")
		cols = st.columns(4)
		for idx, point in enumerate(results):
			payload = point.payload or {}
			path = payload.get("path")
			label = payload.get("label")
			try:
				if path and os.path.exists(path):
					img = Image.open(path).convert("RGB")
					col = cols[idx % len(cols)]
					with col:
						# Similarité approximative = 1 - distance (cosine)
						sim = 1.0 - float(point.score)
						caption = f"{os.path.basename(path)} | sim={sim:.3f}"
						if label:
							caption = f"[{label}] " + caption
						st.image(img, use_column_width=True, caption=caption)
				except Exception:
				pass
	else:
		st.info("Aucun résultat à afficher.")

st.caption("Modèle: microsoft/resnet-50 · Base vectorielle: Qdrant")
