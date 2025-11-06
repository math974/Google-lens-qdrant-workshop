from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional
import hashlib

from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from embedding import ImageEmbedder, SUPPORTED_IMAGE_EXTENSIONS


def is_image_file(path: Path) -> bool:
	return path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def scan_images(root_dir: Path) -> List[Path]:
	files: List[Path] = []
	for p in root_dir.rglob("*"):
		if p.is_file() and is_image_file(p):
			files.append(p)
	return sorted(files)


def make_point_id_from_path(p: Path) -> str:
	return hashlib.sha1(str(p.resolve()).encode("utf-8")).hexdigest()


def get_label_from_path(p: Path, dataset_root: Path) -> Optional[str]:
	try:
		rel = p.relative_to(dataset_root)
	except ValueError:
		return None
	parts = rel.parts
	return parts[0] if len(parts) >= 2 else None


def create_collection_if_missing(client: QdrantClient, collection_name: str, vector_size: int) -> None:
	try:
		info = client.get_collection(collection_name)
		existing_size = info.config.params.vectors.size  # type: ignore[attr-defined]
		if existing_size != vector_size:
			raise RuntimeError(
				f"La collection existe avec size={existing_size}, attendu={vector_size}. "
				"Veuillez changer de nom de collection ou supprimer l'existante."
			)
	except Exception:
		client.create_collection(
			collection_name=collection_name,
			vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
		)


def load_image_safely(path: Path) -> Optional[Image.Image]:
	try:
		img = Image.open(path).convert("RGB")
		return img
	except Exception:
		return None


def main() -> None:
	load_dotenv()

	parser = argparse.ArgumentParser(description="Ingestion d'images -> embeddings -> Qdrant")
	parser.add_argument("--dataset-dir", type=str, default=os.getenv("DATASET_DIR"), required=False,
		help="Chemin du dataset (dossier racine des images)")
	parser.add_argument("--collection", type=str, default=os.getenv("QDRANT_COLLECTION", "clothing_images"))
	parser.add_argument("--qdrant-url", type=str, default=os.getenv("QDRANT_URL", "http://localhost:6333"))
	parser.add_argument("--qdrant-api-key", type=str, default=os.getenv("QDRANT_API_KEY"))
	parser.add_argument("--batch-size", type=int, default=int(os.getenv("BATCH_SIZE", "32")))
	args = parser.parse_args()

	if not args.dataset_dir:
		raise SystemExit("--dataset-dir manquant et variable DATASET_DIR non définie")

	dataset_dir = Path(args.dataset_dir).expanduser().resolve()
	if not dataset_dir.exists():
		raise SystemExit(f"Dataset introuvable: {dataset_dir}")

	print(f"Dataset: {dataset_dir}")
	print(f"Collection: {args.collection}")
	print(f"Qdrant URL: {args.qdrant_url}")

	client = QdrantClient(url=args.qdrant_url, api_key=args.qdrant_api_key)
	embedder = ImageEmbedder()

	image_paths = scan_images(dataset_dir)
	if not image_paths:
		raise SystemExit("Aucune image trouvée dans le dossier fourni.")
	print(f"Images trouvées: {len(image_paths)}")

	# Prépare un premier batch pour déterminer la dimension et créer la collection si besoin
	first_batch_paths = image_paths[: args.batch_size]
	first_batch_images = [img for p in first_batch_paths if (img := load_image_safely(p)) is not None]
	first_vectors = embedder.embed_images(first_batch_images, batch_size=args.batch_size)
	vector_size = int(first_vectors.shape[1])

	create_collection_if_missing(client, args.collection, vector_size)

	# Upsert de tous les points
	for start in tqdm(range(0, len(image_paths), args.batch_size), desc="Ingestion"):
		batch_paths = image_paths[start : start + args.batch_size]
		batch_images: List[Image.Image] = []
		valid_paths: List[Path] = []
		for p in batch_paths:
			img = load_image_safely(p)
			if img is not None:
				batch_images.append(img)
				valid_paths.append(p)

		if not batch_images:
			continue

		vectors = embedder.embed_images(batch_images, batch_size=args.batch_size)

		points = []
		for vec, path in zip(vectors, valid_paths):
			pid = make_point_id_from_path(path)
			payload = {
				"path": str(path.resolve()),
				"filename": path.name,
				"label": get_label_from_path(path, dataset_dir),
			}
			points.append(PointStruct(id=pid, vector=vec.tolist(), payload=payload))

		client.upsert(collection_name=args.collection, points=points)

	print("Ingestion terminée.")


if __name__ == "__main__":
	main()
