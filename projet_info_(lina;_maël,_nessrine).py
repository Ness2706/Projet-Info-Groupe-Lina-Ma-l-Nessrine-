
#cellule pour importer 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

df = pd.read_csv('Titanic-Dataset.csv')
df.head(10)

 
df=df.drop(["Name", "Ticket","Fare","Cabin","PassengerId"],axis=1) #pour que ca marche importer numpy
df.head(10)


df.isnull().sum() #nombre de données qui manque dans chaque categorie


df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0]) # on remplace les 2 valeures qui manque pour embarked par la lettre la plus frequante et si ya egalité on prend la premiere d'où le [0]
df["Age"] = df ["Age"].fillna(df["Age"].mean())
df.head(10)


print(df.loc[[61, 829]]) # pour verifier que les données manquantes on bien ete completees
print(df.loc[[5, 17, 19], "Age"]) # pour l'age on verifie juste pour les 3 premier passagers qui n'avaient pas d'age, ils ont le meme age qui est la moyenne de tous les ages donc on peut considerer qyue ca a marché pour les 177 passagers


df["Sex"] = df["Sex"].map({"male": 0, "female": 1}) #on transforme les valeurs string en int 
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})
df.head(15)


X=df[["Sex","Age","SibSp","Parch","Pclass"]] #importer le model sklearn en haut, on commence le modele
y=df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20, random_state=42
)

essaie1 = LinearSVC(C=0.03162277660168379)
essaie1.fit(X_train, y_train)
y_pred = essaie1.predict(X_test)
print(y_pred)
print(essaie1.score(X_test,y_test))

# Tester un personnage imaginaire
def demander(question, conversion, est_valide):
    while True:
        try:
            valeur = conversion(input(question).strip().replace(",", "."))
            if est_valide(valeur):
                return valeur
        except ValueError:
            pass
        print("Réponse non valide, réessaie.")

sexe = demander("Sexe (0 = homme, 1 = femme) : ", int, lambda v: v in (0, 1))
age = demander("Âge : ", float, lambda v: 0 <= v <= 120)
sibsp = demander("Nombre de frères, sœurs et conjoint à bord : ", int, lambda v: v >= 0)
parch = demander("Nombre de parents et enfants à bord : ", int, lambda v: v >= 0)
classe = demander("Classe (1, 2 ou 3) : ", int, lambda v: v in (1, 2, 3))

nouveau = pd.DataFrame([{"Sex": sexe, "Age": age, "SibSp": sibsp,
                         "Parch": parch, "Pclass": classe}])

if essaie1.predict(nouveau)[0] == 1:
    print("Prédiction : ce personnage survit.")
else:
    print("Prédiction : ce personnage ne survit pas.")