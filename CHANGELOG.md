# Journal des modifications — version finale

## Statistiques et données
- Conservation octet par octet des 7 fichiers Excel et CSV historiques ; nouveau manifeste SHA-256.
- Fusion auditée en mémoire ; correction des données imputées 2015 et des six taux communaux 2021 imputés à 70,89 % dans la couche analytique, sans écriture sur les sources.
- Distinction des quatre agrégations de participation et des taux officiels ; correction de la proportion de communes rurales.
- Comparaison historique sur 1 497 communes ; Wilcoxon apparié corrigé.
- Analyse des sièges stratifiée par type ; suppression du test par circonscription qui ignorait la dépendance intra-commune.
- Diagnostic descriptif sous 50 %, quatrième catégorie Pre incluse, scénarios arithmétiques explicités, écarts structurels hors échantillon et consultation descriptive des communes.
- K-means recalculé (k=3 à 6), analyse de sensibilité sans `stable`, profils et ACP, non-classés explicites.
- Modèles réentraînés avec scikit-learn 1.8.0, métriques hors échantillon et par pli, baseline, erreur et confusion ; artefacts v2 séparés.

## Application et dépôt
- Refonte complète de `app.py` : template institutionnel, palette Maroc sobre, navigation latérale, cartes KPI, neuf pages, graphiques Plotly, filtres, export CSV de sélection, simulateur avec contrôle de version et d'historique.
- Fonctions partagées `analyse.py`, `entrainement.py`, caches Streamlit, chemins pathlib, traitement des erreurs et des filtres vides.
- Nouveau notebook structuré en 13 sections, exécuté ; option de réentraînement sans écrasement des fichiers historiques.
- README aligné, thème `.streamlit/config.toml`, dépendances épinglées, `.gitignore`, tests et documentation de validation.
- Retrait des métadonnées Git et checkpoints de l'archive livrée (aucune suppression des données sources).
