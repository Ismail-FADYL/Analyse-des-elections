"""Contrôles fonctionnels des calculs, artefacts et modèles."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'projet_streamlit'))
import numpy as np
import pandas as pd
import joblib,sklearn
from analyse import *

d=charger_donnees();c=communes_uniques(d);res=lire_resultats(); i=indicateurs(d)
assert len(d)==21582 and len(c)==1503 and d.idCirconscription.is_unique
assert c.turnout_pct.isna().sum()==6 and i['communes_avec_taux']==1497
assert c.a_donnees_2015.eq(0).sum()==6 and d.a_donnees_2015.eq(0).sum()==41
assert set(c.loc[c.a_donnees_2015.eq(0),'commune_name'])=={'Casablanca','Fès','Marrakech','Rabat','Salé','Tanger'}
assert d.loc[d.a_donnees_2015.eq(0),['turnout_2015','lead_2015','lead_2015_4','cluster','cluster_nom']].isna().all().all()
assert c.loc[c.a_donnees_2015.eq(0),['evolution','stable']].isna().all().all()
assert i['communes_rurales']==1143 and np.isclose(i['pct_communes_rurales'],76.04790419161677)
assert np.isclose(i['moyenne_commune'],69.03540414161657)
assert d[d.sous_50].commune_type.value_counts().to_dict()=={'R':597,'M':523,'H':226,'Pre':18}
assert d.nSieges.ge(3).sum()==116
assert tests_stat(d)['paired']==1497
assert 19 < regions(d).set_index('region_name').loc['Oriental','pct_sous_50'] < 20
cl=pd.read_csv(OUT/'clusters.csv',dtype={'commune_code':str}); assert len(cl)==1497 and cl.cluster.nunique()==4 and cl.commune_code.is_unique
assert set(cl.commune_code)==set(c.loc[c.a_donnees_2015.eq(1),'commune_code'])
assert res['sklearn']==sklearn.__version__
assert all(res['audit_sources'][k] for k in ['taux_circ_identiques','historique_identique','taux_communes_identiques','premiers_partis_2021_identiques','premiers_partis_2015_identiques','codes_communes_identiques'])
assert res['n_ml']==21541 and res['communes_ml']==1497
from sklearn.model_selection import GroupKFold
ml=d[d.a_donnees_2015.eq(1)].reset_index(drop=True)
for tr,te in GroupKFold(5).split(ml,groups=ml.commune_code): assert not set(ml.commune_code.iloc[tr]) & set(ml.commune_code.iloc[te])
for name,cols in [('regression',REG_NUM+REG_CAT),('classification',CLF_NUM+CLF_CAT)]:
    m=joblib.load(OUT/f'{name}.joblib');x=ml[cols].head(10);p=m.predict(x);assert len(p)==10
    if name=='classification': assert np.allclose(m.predict_proba(x).sum(axis=1),1)
    else: assert np.isfinite(p).all()
assert np.array(res['matrice_confusion']).sum()==len(ml)
for fname,n in [('regression_oof.csv',len(ml)),('residus_oof.csv',len(d))]:
    f=pd.read_csv(OUT/fname);assert len(f)==n and f.idCirconscription.is_unique
    assert np.isfinite(f.select_dtypes('number').to_numpy()).all()
print('OK : intégrité analytique, historiques, effectifs, cinq plis disjoints, clusters, scores, prédictions, probabilités et résidus.')
