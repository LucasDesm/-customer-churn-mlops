# customer-churn-mlops

Prédiction du désabonnement des clients (dataset *Telco Customer Churn*, Kaggle) avec un workflow MLOps : Git et GitHub pour la collaboration, Optuna pour l'optimisation des hyperparamètres, MLflow pour le suivi des expériences et le registre de modèles.

## Structure du projet

```
customer-churn-mlops/
├── Data/WA_Fn-UseC_-Telco-Customer-Churn.csv   # dataset Kaggle
├── src/
│   ├── config.py                        # chemins, découpage, URI MLflow, nom de l'expérience
│   ├── data_prep.py                     # chargement, nettoyage, encodage, découpage 60/20/20
│   ├── eda.py                           # analyse exploratoire (graphiques dans figures/)
│   ├── evaluation.py                    # métriques, courbe ROC, matrice de confusion
│   ├── optimize_random_forest.py        # étude Optuna du Random Forest
│   ├── optimize_logistic_regression.py  # étude Optuna de la régression logistique
│   └── train_best_model.py              # modèle final + MLflow Model Registry
├── requirements.txt
└── README.md
```

## 1. Installation

```bash
conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install -r requirements.txt
```

Les versions de `requirements.txt` sont celles avec lesquelles les résultats du Random Forest et du modèle final ont été obtenus. Le Random Forest peut donner des résultats légèrement différents avec une autre version de scikit-learn. La régression logistique donne des résultats identiques avec scikit-learn 1.5.1 et 1.9.1.

## 2. Configuration du serveur MLflow

Le serveur de suivi tourne en local. Il se lance depuis la racine du dépôt, dans un terminal dédié qui reste ouvert :

```bash
conda activate mlflow-env
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```

- **Interface** : http://127.0.0.1:5000
- **Runs, paramètres, métriques et registre** : base SQLite `mlflow.db`
- **Artéfacts** (modèles, courbes ROC, matrices de confusion) : dossier `mlartifacts/`
- `mlflow.db` et `mlartifacts/` sont propres à chaque machine et exclus du dépôt par le `.gitignore`.

Les scripts se connectent au serveur avec les valeurs de `src/config.py` :

```python
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")
```

## 3. Données et prétraitement

Les deux modèles utilisent exactement le même prétraitement (`src/data_prep.py`) :

- suppression de `customerID` ;
- conversion de `TotalCharges` en numérique (11 valeurs vides imputées par la médiane) ;
- cible `Churn` encodée en 0/1 ;
- normalisation des variables numériques et encodage one-hot des variables catégorielles ;
- découpage stratifié 60 % train / 20 % validation / 20 % test (`random_state = 42`).

Le prétraitement est ajusté sur le train uniquement.

```bash
python src/data_prep.py   # vérification du découpage
python src/eda.py         # analyse exploratoire
```

## 4. Optimisation des hyperparamètres

Avec le serveur MLflow lancé, dans un second terminal :

```bash
conda activate mlflow-env
python src/optimize_random_forest.py
python src/optimize_logistic_regression.py
```

Chaque script crée une étude Optuna. Ses caractéristiques :

- 30 trials, direction `maximize`, échantillonneur TPE avec une graine de 42 ;
- métrique optimisée : le F1-score sur la validation ;
- un **run parent** (`study_RandomForest` ou `study_LogisticRegression`) et un **run enfant** par trial (`trial_0` à `trial_29`, `nested=True`).

Pour chaque trial, le run enfant enregistre :

- les hyperparamètres (`log_params`) ;
- accuracy, precision, recall, F1-score et ROC-AUC (`log_metrics`) ;
- le modèle (`mlflow.sklearn.log_model`) ;
- la courbe ROC et la matrice de confusion (`log_artifact`).

Le run parent enregistre l'évolution du F1-score (`trial_f1_score`), les meilleurs hyperparamètres (`best_*`) et le meilleur F1 (`best_f1_score`).

Résultats sur la validation :

| Modèle             | Meilleur trial | F1              | Accuracy | Precision | Recall | ROC-AUC |
| ------------------- | -------------- | --------------- | -------- | --------- | ------ | ------- |
| Random Forest       | 21             | **0,634** | 0,772    | 0,553     | 0,743  | 0,836   |
| Logistic Regression | 24             | 0,627           | 0,750    | 0,519     | 0,791  | 0,835   |

## 5. Reproduction du meilleur modèle

Le serveur MLflow doit être lancé et les deux études doivent avoir été exécutées. Ensuite :

```bash
python src/train_best_model.py
```

Le script :

1. compare les runs parents `study_RandomForest` et `study_LogisticRegression` et retient celui qui a le meilleur `best_f1_score` ;
2. récupère ses meilleurs hyperparamètres depuis MLflow ;
3. réentraîne le modèle sur train + validation ;
4. l'évalue une seule fois sur le test, jamais utilisé pendant l'optimisation ;
5. enregistre les métriques (`test_*`), la courbe ROC, la matrice de confusion et le modèle dans un run `final_RandomForest` ;
6. enregistre le modèle dans le **MLflow Model Registry** sous le nom `telco_churn_best_model`, avec l'alias `champion`.

Modèle retenu : **Random Forest**, avec les hyperparamètres suivants :

| Hyperparamètre   | Valeur   |
| ----------------- | -------- |
| n_estimators      | 250      |
| max_depth         | 18       |
| min_samples_split | 19       |
| min_samples_leaf  | 3        |
| max_features      | sqrt     |
| class_weight      | balanced |

Résultats sur le test (1 409 clients) :

| F1    | Accuracy | Precision | Recall | ROC-AUC |
| ----- | -------- | --------- | ------ | ------- |
| 0,634 | 0,772    | 0,553     | 0,743  | 0,843   |

Le modèle enregistré se charge ensuite avec :

```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
model = mlflow.sklearn.load_model("models:/telco_churn_best_model@champion")
```

## 6. Organisation Git

- Une branche par étudiant et par modèle :
  - `feat_Lucas/random_forest_ecriture` ;
  - `feat_Chloe/optuna-logistic-regression`.
- Chaque branche est intégrée à `main` par une Pull Request, relue par l'autre membre du binôme.
