from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
from PIL import Image
# Fallback: AutoImageProcessor (ancien) -> AutoProcessor (nouveau)
try:
	from transformers import AutoImageProcessor as HFImageProcessor  # type: ignore
except Exception:
	from transformers import AutoProcessor as HFImageProcessor  # type: ignore
from transformers import AutoModel


class ImageEmbedder:
	"""Génère des embeddings d'images avec un modèle HF (ResNet-50).

	- Normalise L2 les vecteurs produits
	- Utilise pooler_output si disponible, sinon moyenne spatiale du dernier état caché
	"""

	def __init__(
		self,
		model_name: str = "microsoft/resnet-50",
		device: Optional[str] = None,
	):
		self.model_name = model_name
		if device is None:
			self.device = "cuda" if torch.cuda.is_available() else "cpu"
		else:
			self.device = device

		self.processor = HFImageProcessor.from_pretrained(self.model_name)
		self.model = AutoModel.from_pretrained(self.model_name)
		self.model.eval()
		self.model.to(self.device)

		self._embedding_dim: Optional[int] = None

	@torch.inference_mode()
	def embed_images(self, images: List[Image.Image], batch_size: int = 16) -> np.ndarray:
		"""Calcule les embeddings pour une liste d'images et les renvoie normalisés (N, D)."""
		if not images:
			return np.zeros((0, self.embedding_dimension), dtype=np.float32)

		vectors: List[np.ndarray] = []
		for start_idx in range(0, len(images), batch_size):
			batch = images[start_idx : start_idx + batch_size]
			inputs = self.processor(images=batch, return_tensors="pt")
			inputs = {k: v.to(self.device) for k, v in inputs.items()}

			outputs = self.model(**inputs)
			if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
				emb = outputs.pooler_output  # (B, D)
			else:
				last_hidden = outputs.last_hidden_state  # (B, C, H, W)
				# Global Average Pooling
				emb = last_hidden.mean(dim=(-1, -2))  # (B, C)

			# L2 normalisation
			emb = torch.nn.functional.normalize(emb, p=2, dim=1)
			vectors.append(emb.detach().cpu().numpy().astype(np.float32))

		return np.concatenate(vectors, axis=0)

	@torch.inference_mode()
	def embed_image(self, image: Image.Image) -> np.ndarray:
		return self.embed_images([image], batch_size=1)[0]

	@property
	def embedding_dimension(self) -> int:
		"""Dimension de l'espace d'embedding, déterminée à la première requête."""
		if self._embedding_dim is not None:
			return self._embedding_dim
		dummy = Image.new("RGB", (224, 224), color=(0, 0, 0))
		vec = self.embed_image(dummy)
		self._embedding_dim = int(vec.shape[-1])
		return self._embedding_dim


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
