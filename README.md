# Dépistage du diabète (projet MLOps)

Prédit si une patiente est diabétique à partir de 8 mesures. Projet en binôme.

## La chaîne

```mermaid
flowchart LR
  D[Données] --> T[Entraînement + MLflow] --> R[Registry] --> A[API FastAPI] --> C[Docker] --> CI[GitHub Actions / Jenkins] --> G[GHCR] --> K[Kubernetes]
```

## Lancer en local

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m training.train_mlflow
python -m registry.register_model
python -m registry.exporter_modele
python -m pytest -v
docker compose -f docker/docker-compose.yml up --build
```

API : http://localhost:8000/docs, MLflow : http://localhost:5000

## Webhook Jenkins

1. Créer un job Pipeline, « Pipeline script from SCM », branche `*/develop`.
2. Cocher « GitHub hook trigger for GITScm polling ».
3. Exposer Jenkins : `ngrok http 8080`.
4. GitHub, Settings, Webhooks : `https://<adresse-ngrok>/github-webhook/`, type `application/json`, événement push.
