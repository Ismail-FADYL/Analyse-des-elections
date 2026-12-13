# Observatoire électoral du Maroc | 2015–2021

Projet universitaire de Data Science consacré aux élections communales. Analyse descriptive et exploratoire, historique apparié, modèles rétrospectifs, typologie exploratoire et tests statistiques. Le tableau de bord est non partisan : il ne prédit pas un futur scrutin et ne recommande aucune action électorale ciblée.

## Démarrage rapide

Utiliser Python 3.13 (environnement de calcul testé : Python 3.13.5) et ouvrir un terminal à la racine, après extraction du ZIP. Les artefacts v2 sont déjà inclus ; il n'est pas nécessaire de réentraîner les modèles pour lancer l'application.

```bash
python -m venv .venv
```

Sous Windows PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
```

Sous Linux/macOS : `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
streamlit run projet_streamlit/app.py
```

Ouvrir l'adresse locale affichée par Streamlit (habituellement `http://localhost:8501`). Aucun compte, API payante ni service externe n'est nécessaire. Les liens documentaires externes sont facultatifs. Si l'installation échoue, vérifier la version de Python et que l'environnement virtuel est actif.

## Notebook et reproductibilité

```bash
jupyter lab
```

Ouvrir `code_projet.ipynb` depuis la racine et exécuter toutes les cellules. Par défaut, le notebook réutilise les artefacts fournis, rejoue la fusion en mémoire, contrôle les taux des sources et affiche les résultats. Mettre `RECALCULER = True` pour réentraîner ou lancer :

```bash
python projet_streamlit/entrainement.py
```

Les nouveaux fichiers sont écrits exclusivement dans `projet_streamlit/artefacts_v2/`. Redémarrer Streamlit après un réentraînement pour renouveler ses caches. Les anciens modèles et CSV restent présents pour assurer la conservation de l'archive, mais ne sont plus utilisés pour les scores, les prédictions et les diagnostics (sauf `donnees_streamlit.csv`, source analytique historique immuable). Les modèles v2 sont générés avec scikit-learn 1.8.0 ; l'application vérifie cette version avant le simulateur. Les anciennes versions 1.7.2 ne sont pas chargées.

## Arborescence

```text
Analyse-des-elections/
├── code_projet.ipynb                 # Notebook corrigé et exécuté
├── README.md
├── requirements.txt
├── CHANGELOG.md
├── VALIDATION.md
├── SHA256_ORIGINAUX.json
├── .gitignore
├── .streamlit/config.toml
├── communes-elections-2021-circonscription-1-0.xlsx
├── dataset_elections_maroc_complet.xlsx
├── dataset_many_to_one.xlsx
├── dataset_clean.xlsx
├── projet_streamlit/
│   ├── app.py                        # Neuf pages
│   ├── analyse.py                    # Calculs communs au notebook et à l'app
│   ├── entrainement.py               # Entraînement et export reproductibles
│   ├── donnees_streamlit.csv         # Source analytique historique, inchangée
│   ├── config_streamlit.json         # Configuration historique (non utilisée)
│   ├── modele_regression.joblib      # Modèle historique (non utilisé)
│   ├── modele_classification.joblib  # Modèle historique (non utilisé)
│   ├── communes_en_retrait.csv       # Export historique (non utilisé)
│   ├── priorite_regions.csv          # Export historique (non utilisé)
│   └── artefacts_v2/
│       ├── resultats.json
│       ├── regression.joblib
│       ├── classification.joblib
│       ├── regression_oof.csv
│       ├── residus_oof.csv
│       └── clusters.csv
└── tests/
    ├── test_integrite.py
    ├── test_analyse.py
    ├── test_interface.py
    └── verifier_streamlit.py
```

Le répertoire `.git` et les checkpoints ont été retirés de cette archive de livraison. Le `.gitignore` empêche de nouveaux ajouts accidentels de données volumineuses ; il ne réécrit pas l'historique Git d'un dépôt existant. Tous les fichiers de données d'origine sont inclus dans le ZIP.

## Navigation de l'application

| Page | Fonction |
|---|---|
| Tableau de bord | KPI, repères officiels, agrégations distinctes |
| Exploration | Filtres région, province, type ; distributions, sièges, corrélations, export de sélection |
| Comparaison 2015–2021 | Évolution et transitions des premiers partis ; exclusions explicites |
| Modèles prédictifs | Scores hors échantillon, erreur, confusion et plis |
| Simulateur | Démonstration rétrospective ; refus si historique absent |
| Typologie | Profils, silhouette, ACP et recherche de commune |
| Tests statistiques | IC, Kruskal-Wallis, Mann-Whitney, khi-deux, Wilcoxon |
| Analyse prescriptive | Diagnostic descriptif sous un seuil et résidus hors échantillon |
| Méthodologie et limites | Provenance, audit, sources et limites |

## Résultats vérifiés

- 21 582 circonscriptions analytiques, 1 503 communes, 12 régions. 1 143 communes rurales (76,05 % des communes, et non 71,9 %) ; participation moyenne rurale : 71,89 %. La moyenne H/M sur les taux disponibles est 59,78 %.
- Moyenne par commune (1 497 taux 2021 disponibles sur 1 503 communes) : 69,04 % ; par circonscription : 70,00 %. Moyenne des communes pondérée par les sièges : 67,30 % ; moyenne des circonscriptions pondérée par les sièges : 65,83 %. Le taux officiel annoncé le 8 septembre 2021 est 50,18 % pour le triple scrutin.
- 6 communes / 41 circonscriptions sans historique apparié. Les comparaisons historiques utilisent 1 497 communes ; les modèles historiques, 21 541 circonscriptions. Les six communes restent incluses dans les descriptions 2021 par circonscription. Leur taux communal 2021 est aussi manquant dans le classeur et imputé à 70,89 % dans le CSV ; cette valeur est désormais masquée dans la couche analytique. Les analyses utilisant le premier parti 2021 (disponible) conservent ces communes.
- 116 circonscriptions de 3 sièges et plus : moyenne 34,04 %, contre 70,20 % pour 1–2 sièges. Les six grandes villes non appariées représentent 41 de ces 116 lignes. Le type de commune et le contexte urbain sont des facteurs de confusion possibles ; aucune causalité établie.
- 1 364 circonscriptions sous 50 % : 597 rurales, 523 municipales, 226 urbaines, 18 de catégorie Pre (libellé exact non documenté). Oriental : 19,45 % des circonscriptions sous 50 %. Moyenne des circonscriptions sous 50 % : 42,21 % ; écart arithmétique au seuil : 7,79 points.
- Avec scikit-learn 1.8.0 : régression linéaire R² = 0,3902 et MAE = 7,29 points ; Gradient Boosting R² = 0,3910 et MAE = 7,29 points. Scores proches. Régression logistique F1-macro = 0,3853 (prédictions hors échantillon agrégées). Le R² intra-commune de 0,5425 sur toutes les circonscriptions (0,5317 sur l'échantillon apparié) utilise les cibles observées 2021 : ce n'est ni une performance prospective ni un plafond.
- K-means : silhouette k=4 = 0,2672 ; k=6 = 0,2755. k=4 retenu pour la lisibilité. Stabilité moyenne de 0 % et 100 % dans les deux profils compétitifs ; le Rand ajusté avec/sans `stable` vaut 0,323.

Les scores sont calculés avec la version testée 1.8.0, pas avec la version 1.9.1 citée dans l'audit initial. Les différences de version et d'agrégation des scores rendent certaines valeurs non directement comparables.

## Sources, données et limites

- Tafra. *Résultats des élections communales marocaines de 2021, au niveau circonscription*. Rabat, 2022. Version 1.0.0, licence CC BY 4.0 ; résultats copiés depuis elections.ma. Dictionnaire et notes inclus dans le fichier original.
- `dataset_elections_maroc_complet.xlsx`, feuille `06_Communes_2015_2021` : classeur fourni ; provenance détaillée non certifiée au-delà de ses métadonnées.
- [Hespress, 8 septembre 2021](https://fr.hespress.com/223506-elections-2021-un-taux-de-participation-de-5018.html) et [SNRTnews, 8 septembre 2021](https://snrtnews.com/fr/article/elections-un-taux-de-participation-encourageant-aux-regions-du-sud) : annonce du ministère de l'Intérieur, 50,18 % au niveau national et 58,30 % à Dakhla–Oued Ed-Dahab. Dans les données : 81,93 % en moyenne par circonscription à Dakhla (79,70 % par commune). Pas de comparaison directe de ces périmètres.
- `nInscrits` est vide dans les 21 584 lignes brutes ; le dictionnaire décrit `txParticipation` sans spécifier son dénominateur. Les deux taux hors intervalle sont exclus de la couche analytique historique, conservés dans les fichiers sources. Aucun nombre d'électeurs ne peut être calculé.
- GroupKFold 5 plis par `commune_code`, transformations ajustées dans chaque pli. La disponibilité ex ante des variables structurelles de 2021 (sièges, `nb_circ`) est supposée, pas établie. Pas de validation sur une année future ; pas de conclusion causale.
- Le premier parti est le premier en voix ; les égalités suivent la convention historique `idxmax`, dont 120 lignes à égalité. Ce n'est pas nécessairement un parti seul élu.
- Les tests et les IC sont exploratoires, avec dépendance spatiale possible ; pas de correction de multiplicité. Cartographie non incluse faute de référentiel géographique fiable fourni.

## Vérification

```bash
python tests/test_integrite.py
python tests/test_analyse.py
python tests/test_interface.py
python tests/verifier_streamlit.py
```

Les trois premiers scripts ont été exécutés dans l'environnement de livraison. Le dernier nécessite une installation de Streamlit ; voir `VALIDATION.md` pour les limites exactes des essais. Les empreintes de tous les fichiers historiques Excel/CSV sont comparables avec l'archive initiale.

Auteur du travail initial : non renseigné dans les fichiers transmis (identité, filière et encadrement à compléter uniquement sur information confirmée).
