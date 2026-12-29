from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

dossier = Path(__file__).parent
df = pd.read_csv(dossier / "Titanic-Dataset.csv")

# Même préparation que dans le script principal
df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
X = df[["Sex", "Age", "SibSp", "Parch", "Pclass"]]
y = df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

pipeline = make_pipeline(StandardScaler(), LinearSVC(max_iter=10000))
grille = {"linearsvc__C": np.logspace(-4, 2, 13)}
recherche = GridSearchCV(pipeline, grille, cv=5)
recherche.fit(X_train, y_train)
print("Meilleur C :", recherche.best_params_["linearsvc__C"])

# Preuves enregistrées dans des fichiers
res = pd.DataFrame(recherche.cv_results_)
plt.errorbar(grille["linearsvc__C"], res["mean_test_score"], #trace le score moyen pour chaque C, avec une barre représentant l'écart-type.
             yerr=res["std_test_score"], marker="o")
plt.xscale("log") 
plt.xlabel("C") 
plt.ylabel("Score en validation croisée") 
plt.savefig(dossier / "choix_C.png") # enregistre le graphique en image sous choix_C.png