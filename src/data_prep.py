import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import DATA_PATH, RANDOM_STATE, TARGET, TEST_SIZE, VAL_SIZE

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data():
    """Charge le dataset, nettoie les types et encode la cible."""
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["customerID"])
    # TotalCharges contient des espaces vides : ils deviennent des NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})
    return df


def split_data(df):
    """Découpage stratifié : 60 % train, 20 % validation, 20 % test."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VAL_SIZE / (1 - TEST_SIZE),
        stratify=y_temp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(X):
    """Imputation, normalisation et encodage (ajustés sur le train seulement)."""
    categorical_cols = [c for c in X.columns if c not in NUMERIC_COLS]
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = OneHotEncoder(drop="if_binary", handle_unknown="ignore")
    return ColumnTransformer([
        ("num", numeric, NUMERIC_COLS),
        ("cat", categorical, categorical_cols),
    ])


if __name__ == "__main__":
    df = load_data()
    print("Dimensions :", df.shape)
    print("Valeurs manquantes :")
    print(df.isna().sum()[df.isna().sum() > 0])
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    for name, X, y in [("Train", X_train, y_train),
                       ("Validation", X_val, y_val),
                       ("Test", X_test, y_test)]:
        print(f"{name} : {X.shape}, taux de churn = {y.mean():.3f}")
    preprocessor = build_preprocessor(X_train)
    print("Après prétraitement :", preprocessor.fit_transform(X_train).shape)