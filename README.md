# Élections communales 2021 au Maroc : participation et parti gagnant

Mini-projet d'analyse de données. Question : **qu'est-ce qui explique la participation et le choix du parti gagnant dans les communes marocaines ?**

Le projet fusionne les résultats par circonscription (2021) avec ceux de 2015, puis enchaîne les analyses descriptive, exploratoire, prédictive, inférentielle et prescriptive. Une application Streamlit permet d'explorer les résultats et de faire des simulations.

## Contenu du dossier

```
projet/
├── code_projet.ipynb                  # Notebook complet (fusion → analyses → sauvegarde)
├── app.py                             # Application Streamlit
├── requirements.txt                   # Dépendances de l'application
├── dataset_elections_maroc_complet.xlsx              # Données source 1 (communes 2015 et 2021)
├── communes-elections-2021-circonscription-1-0.xlsx  # Données source 2 (circonscriptions 2021)
├── dataset_many_to_one.xlsx           # Créé par le notebook (fusion)
├── dataset_clean.xlsx                 # Créé par le notebook (données nettoyées)
├── projet_streamlit/                  # Créé par le notebook (section 9), utilisé par l'app
│   ├── modele_regression.joblib
│   ├── modele_classification.joblib
│   ├── donnees_streamlit.csv
│   ├── priorite_regions.csv
│   ├── communes_en_retrait.csv
│   └── config_streamlit.json
└── rapport/                           # Rapport LaTeX (rapport.tex + figures/)
```

## Données

| Fichier | Contenu |
|---|---|
| `communes-elections-2021-circonscription-1-0.xlsx` (feuille `données`) | 21 584 circonscriptions, 58 colonnes (Tafra / elections.ma) |
| `dataset_elections_maroc_complet.xlsx` (feuille `06_Communes_2015_2021`) | 1 503 communes pour 2015 et 2021, 63 colonnes |

Les deux fichiers sont fusionnés sur `idCommune` (relation plusieurs-à-un). Après nettoyage : **21 582 circonscriptions, 1 503 communes, 12 régions**. Les deux fichiers Excel doivent se trouver dans le même dossier que le notebook.

## Installation

Python 3.10 ou plus récent est recommandé.

```bash
pip install -r requirements.txt
pip install openpyxl jupyter     # pour lire et écrire les .xlsx dans le notebook
```

## Utilisation

### 1. Exécuter le notebook

Ouvrir `code_projet.ipynb` et lancer **toutes les cellules** (Kernel → Restart & Run All). Il crée `dataset_many_to_one.xlsx`, `dataset_clean.xlsx` et le dossier `projet_streamlit/`.

### 2. Lancer l'application

```bash
streamlit run app.py
```

L'application lit le dossier `projet_streamlit/`. Si ce dossier est absent, elle affiche un message demandant d'exécuter d'abord le notebook. Les modèles `.joblib` doivent être chargés avec la même version de scikit-learn que celle utilisée dans le notebook.

### 3. Compiler le rapport

```bash
cd rapport
pdflatex rapport.tex
pdflatex rapport.tex     # deuxième passe pour la table des matières
```

Renseigner d'abord `\auteur`, `\module` et `\encadrant` en haut de `rapport.tex`.

## Méthodes

| Famille | Objectif | Modèles |
|---|---|---|
| Régression | Prédire la participation | Régression linéaire, Gradient Boosting |
| Classification | Prédire le parti gagnant (RNI, PAM, PI, Autres) | Régression logistique, Random Forest |
| Clustering | Regrouper les communes | K-means (k = 4) |

Deux règles pour des résultats honnêtes :
- **Validation croisée par commune** (`GroupKFold`, 5 plis) : une commune n'est jamais à la fois dans l'entraînement et le test.
- **Variables connues avant le scrutin** : région, type de commune, nombre de sièges, résultats de 2015.

L'analyse inférentielle utilise l'intervalle de confiance, Kruskal-Wallis, Mann-Whitney, khi-deux (V de Cramér) et Wilcoxon, sur les communes. L'analyse prescriptive compare la participation réelle à une participation attendue (Gradient Boosting) pour repérer où mobiliser.

## Principaux résultats

- Participation moyenne : **69 %** (IC à 95 % : 68,5 à 69,6). Rural : 71,9 %, urbain : 59,9 %.
- Régression : R² = **0,39**, erreur moyenne de 7 points. Sans la participation de 2015, le R² tombe à 0,24.
- Classification : F1-macro = **0,38** (régression logistique). Seulement 34,5 % des communes gardent le même gagnant entre 2015 et 2021 : le vote est volatil.
- Clustering : 4 profils (bastions d'un parti, compétitives stables, compétitives volatiles, grandes villes peu mobilisées).
- Prescriptif : l'Oriental est la région prioritaire (19,5 % de ses circonscriptions sous 50 % de participation).

## Application Streamlit

| Page | Contenu |
|---|---|
| Accueil | Chiffres clés et repères |
| Exploration | Graphiques filtrables par région et type de commune |
| Simulateur | Estimation de la participation et probabilité de chaque parti |
| Typologie | Les 4 groupes de communes et recherche d'une commune |
| Tests statistiques | Intervalle de confiance et tests d'hypothèses |
| Mobilisation | Régions prioritaires et communes en retrait |
| Méthode | Démarche, scores des modèles et limites |

## Limites

- Seulement deux élections (2015 et 2021) et pas de nombre d'inscrits.
- Corrélation n'est pas causalité.
- Les modèles décrivent des liens structurels : ils ne prévoient pas les résultats d'une prochaine élection.
- La silhouette du clustering est modeste (0,27) : la typologie est descriptive.

## Auteur

[Nom et prénom] — [Module / Filière] — [Année]