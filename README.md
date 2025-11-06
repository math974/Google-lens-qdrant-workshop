# Mini-application de recherche d'images (ResNet-50 + Qdrant + Streamlit)

## Objectif
- Extraire des embeddings d'images via `microsoft/resnet-50`
- Stocker dans Qdrant
- Rechercher les plus proches et afficher via Streamlit

## Prérequis
- Python 3.10+
- Compte Qdrant Cloud (ou Qdrant local)
- Dataset: `https://www.kaggle.com/datasets/tsilaandriantsoa/clothing-dataset-small`

## Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> Remarque Torch: selon la plateforme, il peut être nécessaire d'installer `torch`/`torchvision` via les instructions officielles: https://pytorch.org/get-started/locally/

## Configuration
Copiez `env.example` vers `.env` et remplissez les valeurs:

```bash
cp env.example .env
```

Variables utiles:
- `QDRANT_URL` et `QDRANT_API_KEY`
- `QDRANT_COLLECTION` (ex: `clothing_images`)
- `DATASET_DIR` (chemin absolu vers le dossier du dataset)
- `BATCH_SIZE` (optionnel, par défaut 32)

## Ingestion des embeddings
```bash
python get_embeddings.py --dataset-dir "$DATASET_DIR"
# Options:
#   --collection NOM_COLLECTION
#   --qdrant-url URL
#   --qdrant-api-key CLE
#   --batch-size N
```

Le script:
- Parcourt récursivement les images
- Calcule les embeddings (ResNet-50)
- Crée la collection si nécessaire (cosine)
- Upsert les points (payload: `path`, `filename`, `label`)

## Lancer l'application Streamlit
```bash
streamlit run app.py
```

Dans la sidebar, configurez l'URL Qdrant, la clé API et la collection.
Chargez une image: les résultats s'affichent en grille avec une similarité ~ `1 - distance` (cosine).

## Dépannage
- Collection existante avec mauvaise dimension: changez `QDRANT_COLLECTION` ou supprimez la collection côté Qdrant.
- Torch CUDA non dispo: le code bascule sur CPU automatiquement.
- Certaines images corrompues sont ignorées en ingestion.