import matplotlib.pyplot as plt
import pandas as pd

from config import ROOT_DIR, TARGET
from data_prep import NUMERIC_COLS, load_data

FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

df = load_data()

print(df[NUMERIC_COLS].describe().round(2))
print("\nRépartition de la cible :")
print(df[TARGET].value_counts(normalize=True).round(3))
for col in ["Contract", "InternetService", "PaymentMethod"]:
    print(f"\nTaux de churn par {col} :")
    print(df.groupby(col)[TARGET].mean().round(3))

# 1. Répartition de la cible
ax = df[TARGET].map({0: "No", 1: "Yes"}).value_counts().plot.bar(rot=0)
ax.set_title("Répartition de la variable Churn")
ax.set_ylabel("Nombre de clients")
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_cible.png", dpi=150)
plt.close()

# 2. Variables numériques selon le churn
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, NUMERIC_COLS):
    for value, label in [(0, "Reste"), (1, "Part")]:
        ax.hist(df.loc[df[TARGET] == value, col].dropna(),
                bins=30, alpha=0.6, label=label)
    ax.set_title(col)
    ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_numeriques.png", dpi=150)
plt.close()

# 3. Taux de churn par type de contrat
ax = df.groupby("Contract")[TARGET].mean().plot.bar(rot=0)
ax.set_title("Taux de churn par type de contrat")
ax.set_ylabel("Taux de churn")
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_contrat.png", dpi=150)
plt.close()

print("\nGraphiques enregistrés dans", FIG_DIR)