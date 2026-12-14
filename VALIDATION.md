# Rapport de validation

## Environnement de livraison

Python 3.13.5 ; scikit-learn 1.8.0 ; pandas 2.2.3 ; numpy 2.3.5 ; scipy 1.17.0 ; Plotly 6.5.2 ; joblib 1.5.3 ; nbclient 0.10.4. Les versions du fichier `requirements.txt` sont fixées pour reproduire les calculs. Streamlit 1.51.0 est la version prévue pour l'interface.

## Contrôles réalisés

| Contrôle | Résultat |
|---|---|
| Lecture et extraction du ZIP source | Réussie |
| Syntaxe des scripts Python | Vérifiée par compilation |
| Intégrité des 7 fichiers historiques Excel/CSV | 7/7 SHA-256 identiques aux octets du ZIP fourni |
| Rejeu de la fusion des deux sources, en mémoire | 21 584 appariements, deux taux hors intervalle, 21 582 lignes analytiques |
| Contrôle des taux historiques, communaux et de circonscription, codes et premiers partis | Identiques aux sources après masquage analytique des imputations |
| Exécution du script d'entraînement complet | Réussie, avec création des artefacts v2 |
| Validation des plis | 5 groupes disjoints, aucun `commune_code` partagé train/test à l'intérieur d'un pli |
| Cohérence des prédictions, probabilités, effectifs, résidus, historique, clusters | Réussie (`tests/test_analyse.py`) |
| Exécution du notebook | Réussie, 11 cellules de code, résultats calculés et sorties enregistrées ; mode réutilisation des artefacts, réentraînement testé séparément |
| Logique des neuf pages | Réussie avec une doublure Streamlit, génération et sérialisation de 25 figures Plotly |
| Cas Casablanca sans historique | Refus du simulateur et typologie non classée vérifiés avec la doublure |
| Filtre Oriental / Berkane / Rurale | Exécution vérifiée avec la doublure |
| Vrai démarrage de Streamlit / navigateur | Non exécuté : Streamlit est absent du conteneur, installation tentée mais aucun paquet disponible dans son index |
| Cartographie | Non réalisée : aucun référentiel de contours géographiques fiable fourni |

La doublure teste les appels aux fonctions de pages, les tableaux, les calculs, la simulation et les graphiques, mais **ne valide pas** le moteur Streamlit, les widgets réels, le CSS, l'accessibilité ou l'aspect visuel dans un navigateur. Le fichier `tests/verifier_streamlit.py` permet de contrôler les neuf pages avec le vrai moteur après installation. Le verrou complet des dépendances transitives n'a pas pu être validé sans Streamlit installé. La compatibilité sur Windows n'a pas été essayée dans cet environnement Linux.

## Reproduire les contrôles

Depuis la racine du projet :

```bash
python -m py_compile projet_streamlit/app.py projet_streamlit/analyse.py projet_streamlit/entrainement.py
python tests/test_integrite.py
python tests/test_analyse.py
python tests/test_interface.py
python tests/verifier_streamlit.py
streamlit run projet_streamlit/app.py
```

Le manifeste `SHA256_ORIGINAUX.json` contient les empreintes calculées directement depuis l'archive reçue. Le test lit les fichiers extraits et compare les empreintes. Les fichiers dérivés v2 ne sont pas inclus dans le manifeste original. Aucune écriture n'a été effectuée dans les 7 sources.

## Décisions méthodologiques et limites restantes

- L’audit supplémentaire a établi que les six communes sans taux 2015 ont aussi un taux communal 2021 manquant dans le classeur (imputation historique 70,89 %). Ces valeurs sont masquées, donc n=1 497 pour les statistiques de taux communaux 2021 ; les 41 taux par circonscription demeurent disponibles.
- Les deux observations hors intervalle sont exclues par le jeu analytique préexistant, pas effacées des fichiers sources. Le notebook rejoue et audite la fusion et les variables principales ; il ne régénère pas toutes les colonnes de l'ancien pipeline de nettoyage.
- Les estimations et probabilités sont conditionnelles aux données structurelles 2021 ; leur disponibilité réelle avant le scrutin n'est pas démontrée. Les prédicteurs ne comprennent pas les résultats de vote 2021, les parts de voix ni les caractéristiques des élus. Aucun test temporel n'est possible sur une seule année cible.
- Les artefacts v2 sont entraînés avec scikit-learn 1.8.0 (version disponible), et non 1.9.1 ou 1.7.2. L'évaluation avec ces deux autres versions n'a pas été exécutée. Les scores fournis sont ceux recalculés, non recopiés de l'ancien JSON. Les anciens modèles et fichiers historiques sont conservés mais inutilisés par l'interface v2.
- La convention de premier parti en cas d'égalité des voix est conservée, signalée dans le notebook et l'application. La catégorie `Pre` est affichée sans développement du sigle, non documenté dans les métadonnées consultées.
- Les tests inférentiels sont exploratoires ; les hypothèses d'indépendance et d'échantillonnage ne sont pas pleinement établies. Aucun effet causal ni scénario d'action électorale n'est déduit des résidus.
- Le taux national annoncé le 8 septembre 2021 et le taux de Dakhla relayés dans la presse ne sont pas directement comparables aux moyennes du jeu. Le nombre d'inscrits est totalement manquant et le dénominateur exact de `txParticipation` non documenté. Voir les liens de sources dans le README et la page de méthode.
- Identité de l'auteur, filière et encadrant non confirmés ; aucune attribution inventée.
