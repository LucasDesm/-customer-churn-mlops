import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import EXPERIMENT_NAME, RANDOM_STATE, TRACKING_URI
from data_prep import build_preprocessor, load_data, split_data
from evaluation import compute_metrics, log_plots

MODEL_NAME = "telco_churn_best_model"
STUDIES = {
    "study_RandomForest": RandomForestClassifier,
    "study_LogisticRegression": LogisticRegression,
}


def get_best_study(experiment_id):
    """Compare les deux runs parents et renvoie celui qui a le meilleur F1 (validation)."""
    best = None
    for study_name in STUDIES:
        runs = mlflow.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.mlflow.runName = '{study_name}' and attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if runs.empty:
            raise RuntimeError(f"Aucun run parent {study_name} : lancer d'abord l'optimisation.")
        run = runs.iloc[0]
        f1 = run["metrics.best_f1_score"]
        print(f"{study_name} : meilleur F1 (validation) = {f1:.4f}")
        if best is None or f1 > best["metrics.best_f1_score"]:
            best = run
    return best


def parse_params(run):
    """a. Récupère les meilleurs hyperparamètres (enregistrés en texte par MLflow)."""
    params = {}
    for column, value in run.items():
        if not column.startswith("params.best_") or pd.isna(value):
            continue
        name = column.removeprefix("params.best_")
        if name == "penalty":
            continue  # L2 est la pénalité par défaut de scikit-learn
        if value == "None":
            params[name] = None
        elif value.lstrip("-").isdigit():
            params[name] = int(value)
        else:
            try:
                params[name] = float(value)
            except ValueError:
                params[name] = value
    return params


if __name__ == "__main__":
    mlflow.set_tracking_uri(uri=TRACKING_URI)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)

    best_run = get_best_study(experiment.experiment_id)
    study_name = best_run["tags.mlflow.runName"]
    params = parse_params(best_run)
    if study_name == "study_LogisticRegression":
        params["max_iter"] = 1000
    print(f"Configuration retenue : {study_name}, hyperparamètres {params}")

    # b. Réentraînement sur train + validation
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(load_data())
    X_full = pd.concat([X_train, X_val])
    y_full = pd.concat([y_train, y_val])

    model = Pipeline([
        ("preprocessor", build_preprocessor(X_full)),
        ("classifier", STUDIES[study_name](random_state=RANDOM_STATE, **params)),
    ])

    with mlflow.start_run(run_name=f"final_{study_name.removeprefix('study_')}") as run:
        model.fit(X_full, y_full)

        # c. et d. Évaluation unique sur le test, jamais utilisé pendant l'optimisation
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_proba)

        mlflow.log_params(params)
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.set_tags({
            "source_study": study_name,
            "source_run_id": best_run["run_id"],
            "train_data": "train + validation",
        })
        log_plots(y_test, y_pred, y_proba)
        model_info = mlflow.sklearn.log_model(
            model, name="model",
            signature=infer_signature(X_test, y_pred),
            serialization_format="cloudpickle",
        )

    # e. Enregistrement dans le MLflow Model Registry
    version = mlflow.register_model(model_uri=model_info.model_uri, name=MODEL_NAME)
    MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version.version)

    print("\nMétriques sur l'ensemble de test :")
    for k, v in metrics.items():
        print(f"  {k:<10} {v:.4f}")
    print(f"\nRun final : {run.info.run_id}")
    print(f"Modèle enregistré : {MODEL_NAME}, version {version.version} (alias champion)")
