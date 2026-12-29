# Projet-Info-Groupe-Lina-Ma-l-Nessrine-

Choix du paramètre C - (fichier Recherche_C.py)

Le script recherche_C.py sert à choisir le paramètre C du modèle LinearSVC.
Il teste 13 valeurs de C, entre 0.0001 et 100, par validation croisée en 5 parts
sur les données d'entraînement uniquement.

La valeur retenue est celle qui obtient le meilleur score moyen : C = 0.03162277660168379.
Le graphique choix_C.png présente les résultats (score moyen et écart-type
pour chaque valeur).

Ce script n'a pas besoin d'être relancé pour utiliser le programme principal,
où la valeur de C est déjà écrite.