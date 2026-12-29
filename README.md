# Projet-Info-Groupe-Lina-Ma-l-Nessrine-

Prédiction de la survie des passagers du Titanic
Projet de Lina, Maël et Nessrine

OBJECTIF
Prédire si un passager aurait survécu à partir de son sexe, de son âge, de sa classe
et des membres de sa famille à bord.

FICHIERS
- projet_info_(lina;_maël,_nessrine).py : programme principal
- recherche_C.py : recherche du paramètre C
- choix_C.png : résultats de cette recherche
- Titanic-Dataset.csv : données, à placer dans le même dossier que les scripts

INSTALLATION
pip install pandas numpy scikit-learn matplotlib

UTILISATION
Depuis le dossier du projet, lancer :
python "projet_info_(lina;_maël,_nessrine).py"
Répondre ensuite aux questions dans le terminal pour tester un personnage
imaginaire.

MÉTHODE
- Les âges manquants sont remplacés par la moyenne.
- Le sexe est converti en nombre (0 = homme, 1 = femme).
- 80 % des passagers servent à l'entraînement et 20 % au test.
- Le modèle utilisé est un SVM linéaire (LinearSVC).

CHOIX DU PARAMÈTRE C - (fichier Recherche_C.py)
Le script recherche_C.py sert à choisir le paramètre C du modèle LinearSVC.
Il teste 13 valeurs de C, entre 0.0001 et 100, par validation croisée en 5 parts
sur les données d'entraînement uniquement.

La valeur retenue est celle qui obtient le meilleur score moyen : C = 0.03162277660168379.
Le graphique choix_C.png présente les résultats (score moyen et écart-type
pour chaque valeur).

Ce script n'a pas besoin d'être relancé pour utiliser le programme principal,
où la valeur de C est déjà écrite.

RÉSULTATS
Environ 79 % de bonnes prédictions sur les données de test.

LIMITES
La prédiction repose sur peu d'informations et sur les seuls passagers du
Titanic. Elle reste une estimation.