# Dépistage du diabète (projet MLOps)

Cette application estime si une patiente est diabétique à partir de 8 mesures, et fournit une probabilité. Elle sert à repérer les personnes à examiner en priorité. Elle ne remplace pas un diagnostic médical.

Projet réalisé en binôme : Zaynab et Eya.

## Les données

Environ 750 lignes après nettoyage, dont à peu près un tiers de patientes diabétiques. Fichier : data/diabetes.csv.

| Variable | Signification |
|---|---|
| Pregnancies | Nombre de grossesses |
| Glucose | Glycémie |
| BloodPressure | Tension diastolique |
| SkinThickness | Épaisseur du pli cutané |
| Insulin | Insuline |
| BMI | Indice de masse corporelle |
| DiabetesPedigreeFunction | Antécédents familiaux |
| Age | Âge |
| Diabetic | Cible : 1 = diabétique, 0 = non |

## Les modèles

| Version | Modèle |
|---|---|
| v1 | Régression logistique, zéros remplacés par la médiane |
| v2 | Forêt aléatoire, zéros conservés |
| v3 | XGBoost, zéros conservés |
| v4 | Vote forêt + XGBoost, seuil de décision optimisé |

Le modèle enregistré comme champion est celui qui a le meilleur F2 en validation croisée. Le F2 donne plus de poids au recall, car un cas de diabète manqué coûte plus cher qu'une fausse alerte. L'analyse des essais est dans [docs/REFLEXION.md](docs/REFLEXION.md).

## La chaîne

mermaid
flowchart LR
  D[Données] --> T[Entraînement + MLflow] --> R[Registry] --> A[API FastAPI] --> C[Docker] --> CI[GitHub Actions / Jenkins] --> G[GHCR] --> K[Kubernetes]

## Structure du dépôt

| Dossier | Contenu |
|---|---|
| data/ | Jeu de données et nettoyage |
| notebooks/ | Exploration |
| training/ | Pipeline, entraînement suivi par MLflow |
| registry/ | Enregistrement et export du modèle |
| api/ | API FastAPI et modèle exporté |
| tests/ | Tests de l'API et de la CI |
| ci/ | Vérification du modèle dans la CI |
| docker/ | Dockerfile et Docker Compose |
| k8s/ | Manifestes Kubernetes |
| docs/ | Réflexion sur les essais |

## Lancer en local

Il faut Python 3.12, Git et Docker Desktop.

py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m training.train_mlflow       # entraîne les 4 versions
python -m registry.register_model     # enregistre la meilleure
python -m registry.exporter_modele    # l'exporte vers api/model
python -m pytest -v
docker compose -f docker/docker-compose.yml up --build

API : http://localhost:8000/docs
MLflow (serveur Docker) : http://localhost:5000
Runs locaux : mlflow ui --backend-store-uri sqlite:///mlflow.db, sans le serveur Docker sur le port 5000


## Utiliser l'API

| Route | Rôle |
|---|---|
| GET /health | Vérifie que l'API répond |
| POST /predict | Renvoie la prédiction et la probabilité |

$patient = '{"Pregnancies":2,"Glucose":120,"BloodPressure":70,"SkinThickness":20,"Insulin":80,"BMI":28.5,"DiabetesPedigreeFunction":0.4,"Age":35}'
Invoke-RestMethod http://localhost:8000/predict -Method Post -ContentType "application/json" -Body $patient

La réponse contient diabetic (0 ou 1) et probability (entre 0 et 1). Une valeur manquante, hors limites ou du mauvais type donne une erreur 422.

## CI/CD

GitHub Actions lance les tests et construit l'image à chaque push sur develop ou projet-*.
Sur develop, l'image est publiée sur GHCR : ghcr.io/zaynabkhribi/mlops-diabete:latest.
Le Jenkinsfile refait l'installation, les tests et la construction de l'image.


### Webhook Jenkins

Créer un job Pipeline, « Pipeline script from SCM », branche */develop.
Cocher « GitHub hook trigger for GITScm polling ».
Exposer Jenkins : ngrok http 8080.
GitHub, Settings, Webhooks : https://<adresse-ngrok>/github-webhook/, type application/json, événement push.


## Kubernetes

Deux réplicas, des sondes sur /health et une mise à jour sans coupure.

minikube start --driver=docker
kubectl apply -f k8s/
kubectl get pods
minikube service diabetes-api --url