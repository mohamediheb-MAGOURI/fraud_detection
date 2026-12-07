# Credit Card Fraud Detection

## Présentation du projet

Ce projet porte sur la détection des transactions bancaires
potentiellement frauduleuses à l'aide de techniques de **Machine
Learning**, dans un contexte où les transactions frauduleuses sont très
minoritaires par rapport aux transactions légitimes.

L'objectif est d'étudier et de comparer différentes approches
d'apprentissage supervisé et non supervisé afin d'identifier les
comportements associés à la fraude, d'évaluer les performances des
modèles et d'analyser les erreurs de classification.

Le projet s'articule autour de trois volets :

-   **Apprentissage supervisé :** classification binaire des
    transactions en deux catégories, légitime ou frauduleuse, à l'aide
    de Decision Tree, K-Nearest Neighbors (KNN), Support Vector Machine
    (SVM), Random Forest et XGBoost. Une régression logistique est
    également utilisée comme modèle de référence.
-   **Apprentissage non supervisé :** utilisation de K-Means pour
    explorer les groupes de transactions et rechercher des comportements
    atypiques, sans utiliser l'étiquette de fraude lors de la
    construction des clusters.
-   **Évaluation et analyse :** comparaison des modèles à l'aide de
    métriques adaptées aux classes déséquilibrées, notamment la
    précision, le rappel, le F1-score, la PR-AUC et les matrices de
    confusion. L'analyse porte également sur les faux positifs, les faux
    négatifs et les fraudes non détectées.

Une attention particulière est accordée au déséquilibre des classes et
au compromis entre la détection d'un maximum de fraudes et la génération
de fausses alertes.

## Jeu de données

Le projet utilise le jeu de données public **Credit Card Fraud
Detection** publié sur Kaggle :

**Lien :** [Fraud Detection --
Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection?select=fraudTrain.csv)

Le jeu de données contient des informations relatives aux transactions,
notamment :

-   la date et l'heure de la transaction ;
-   le montant de la transaction ;
-   les informations liées au commerçant et à sa catégorie ;
-   certaines caractéristiques géographiques ;
-   des informations relatives au titulaire de la carte ;
-   l'étiquette indiquant si la transaction est frauduleuse
    (`is_fraud`).

La variable `is_fraud` constitue la variable cible de la classification
supervisée.

## Obtention des données

1.  Accéder à la page du jeu de données : [Fraud Detection sur
    Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection).
2.  Se connecter à un compte Kaggle. La création d'un compte est
    nécessaire si vous n'en possédez pas.
3.  Télécharger le jeu de données depuis Kaggle.
4.  Récupérer le fichier `fraudTrain.csv` fourni dans le jeu de données.

### Préparation du fichier utilisé dans le projet

Pour réduire la taille du jeu de données et limiter le volume de données
traité, le fichier `fraudTrain.csv` a été filtré afin de conserver
uniquement les transactions dont la date est supérieure ou égale au
**1er août 2019**.

Après chargement du fichier original dans un DataFrame nommé `df`, la
transformation appliquée est la suivante :

``` python
df[df["trans_date_trans_time"] >= pd.Timestamp("2019-08-01")] \
    .reset_index() \
    .drop("index", axis=1) \
    .to_csv("Data.csv", index=False)
```

Cette opération :

-   conserve les transactions à partir du 1er août 2019 inclus ;
-   réinitialise l'index du DataFrame après le filtrage ;
-   supprime l'ancienne colonne d'index ;
-   enregistre le jeu de données obtenu dans le fichier `Data.csv`, sans
    écrire l'index dans le CSV.

**Important :** `Data.csv` est donc une version filtrée de
`fraudTrain.csv`, et non le fichier original complet. Les résultats
expérimentaux du projet se rapportent à cette version préparée des
données.

## Remerciements et source

Les données utilisées dans ce projet proviennent du jeu de données
**Fraud Detection** mis à disposition sur Kaggle par Kartik2112.

-   Source :
    <https://www.kaggle.com/datasets/kartik2112/fraud-detection>
-   Fichier source utilisé : `fraudTrain.csv`
-   Fichier préparé pour le projet : `Data.csv`
-   Filtre appliqué : `trans_date_trans_time >= 2019-08-01`
