"""Test optionnel avec le vrai moteur Streamlit, après installation des dépendances."""
from pathlib import Path
from streamlit.testing.v1 import AppTest
root=Path(__file__).resolve().parents[1]
at=AppTest.from_file(str(root/'projet_streamlit'/'app.py'),default_timeout=60).run()
assert not at.exception, str(at.exception)
for page in ['Tableau de bord','Exploration','Comparaison 2015–2021','Modèles prédictifs','Simulateur','Typologie','Tests statistiques','Analyse prescriptive','Méthodologie et limites']:
    at.sidebar.radio[0].set_value(page).run(timeout=60)
    assert not at.exception, f'{page}: {at.exception}'
    print('OK',page)
print('9 pages exécutées avec le moteur Streamlit. Le rendu visuel navigateur reste un contrôle distinct.')
