import mlflow
import optuna
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import EXPERIMENT_NAME, N_TRIALS, RANDOM_STATE, TRACKING_URI
from data_prep import build_preprocessor, load_data, split_data
from evaluation import compute_metrics, log_plots

STUDY_NAME = "optuna_logistic_regression_Chloe"

X_train, X_val, X_test, y_train, y_val, y_test = split_data(load_data())


def objective(trial):
    # a. Hyperparamètres proposés par Optuna
    params = {
        "C": trial.suggest_float("C", 0.001, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "penalty": trial.suggest_categorical("penalty", ["l2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "max_iter": 1000,
    }

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        # b. Construction du modèle (L2 est la pénalité par défaut de scikit-learn,
        #    l'argument "penalty" est déprécié : on ne le transmet pas)
        model_params = {k: v for k, v in params.items() if k != "penalty"}
        model = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", LogisticRegression(random_state=RANDOM_STATE, **model_params)),
        ])

        # c. Entraînement sur le train
        model.fit(X_train, y_train)

        # d. Prédictions sur la validation
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        # e. Métriques
        metrics = compute_metrics(y_val, y_pred, y_proba)

        # Enregistrement dans MLflow
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model, name="model",
            signature=infer_signature(X_val, y_pred),
            serialization_format="cloudpickle",
        )
        log_plots(y_val, y_pred, y_proba)

    # Suivi de l'évolution du F1-score dans le run parent
    mlflow.log_metric("trial_f1_score", metrics["f1_score"], step=trial.number)
    return metrics["f1_score"]


if __name__ == "__main__":
    mlflow.set_tracking_uri(uri=TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="study_LogisticRegression"):
        study = optuna.create_study(
            study_name=STUDY_NAME,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )
        study.optimize(objective, n_trials=N_TRIALS)

        mlflow.set_tag("study_name", STUDY_NAME)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_f1_score", study.best_value)
        mlflow.log_metric("best_trial_number", study.best_trial.number)

    print(f"Meilleur trial : {study.best_trial.number}")
    print(f"Meilleur F1-score (validation) : {study.best_value:.4f}")
    print(f"Meilleurs hyperparamètres : {study.best_params}")