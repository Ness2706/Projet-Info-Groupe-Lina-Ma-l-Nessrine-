# -*- coding: utf-8 -*-

import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import seaborn as sns
#importation de la base de données Titanic

titanic = sns.load_dataset("titanic")
#df = pd.read_csv("Titanic-Dataset-clean.csv")

#séparation de la base de données en données d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(titanic.drop("survived", axis=1), titanic["survived"], test_size=0.2, random_state=42)

model = LinearSVC()
model.fit(X_train, y_train)



#sexe = random.choice(list(df["Sex"]))
#port = random.choice(list(df["Embarked"]))
#classe = random.choice(list(df["Pclass"]))
#survie = random.choice(list(df["Survived"]))

#print("Sex :", sexe)
#print("Embarked :", port)
#print("Pclass :", classe)   
#print("Survived :", survie)

