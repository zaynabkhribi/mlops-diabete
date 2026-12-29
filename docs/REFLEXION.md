# Réflexion sur les essais

Remplir avec la sortie de `python -m training.lire_runs`.

| Modèle | CV F2 | Rappel test | Précision test | Exactitude test |
|---|---:|---:|---:|---:|
| Régression logistique | 0.709893 | 0.660377 | 0.636364 | 0.751634 |
| Forêt aléatoire | 0.758942 | 0.698113 | 0.637931 | 0.758170 |
| XGBoost | 0.669656 | 0.660377 | 0.660377 | 0.764706 |

## Choix du modèle

Critère : F2 en validation croisée, car un cas de diabète manqué coûte plus cher qu'une fausse alerte.
Modèle retenu :

## Ce qui a changé depuis le premier notebook

Zéros traités comme valeurs manquantes, pipeline scikit-learn, meilleurs paramètres réellement utilisés,
choix par validation croisée.

## Limites

Petit jeu de données. Ce modèle ne remplace pas un diagnostic médical.
