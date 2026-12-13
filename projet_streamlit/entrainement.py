"""Recalcul reproductible des artefacts v2 (aucune écriture dans les données historiques)."""
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (r2_score, mean_absolute_error, root_mean_squared_error, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
from analyse import *

SEED=42

def pipeline(num,cat,model):
    return Pipeline([('prep',ColumnTransformer([('num',StandardScaler(),num),('cat',OneHotEncoder(handle_unknown='ignore'),cat)])),('model',model)])

def reg_metrics(y,p):
    return {'R2':float(r2_score(y,p)),'MAE_points':float(mean_absolute_error(y,p)*100),'RMSE_points':float(root_mean_squared_error(y,p)*100)}

def clf_metrics(y,p):
    return {'Accuracy':float(accuracy_score(y,p)),'Precision_macro':float(precision_score(y,p,average='macro',zero_division=0)),'Rappel_macro':float(recall_score(y,p,average='macro',zero_division=0)),'F1_macro':float(f1_score(y,p,average='macro',zero_division=0))}

def oof(pipe,X,y,groups,classification=False):
    pred=np.empty(len(y),dtype=object if classification else float); folds=[]
    for i,(tr,te) in enumerate(GroupKFold(n_splits=5).split(X,y,groups),1):
        assert not set(groups.iloc[tr]) & set(groups.iloc[te])
        m=clone(pipe).fit(X.iloc[tr],y.iloc[tr]); pred[te]=m.predict(X.iloc[te]); metrics=(clf_metrics if classification else reg_metrics)(y.iloc[te],pred[te]); folds.append({'pli':i,'n_test':len(te),'communes_test':int(groups.iloc[te].nunique()),**metrics})
    return pred,folds

def entrainer():
    OUT.mkdir(parents=True,exist_ok=True)
    df=charger_donnees(); c=communes_uniques(df)
    ml=df[df.a_donnees_2015.eq(1)].reset_index(drop=True); groups=ml.commune_code
    res={'sklearn':sklearn.__version__,'n_ml':len(ml),'communes_ml':groups.nunique(),'regression':[],'classification':[],'plis':{},'classes':PARTIS}
    X=ml[REG_NUM+REG_CAT]; y=ml.txParticipation
    for nom,model in [('Référence moyenne',DummyRegressor()),('Régression linéaire',LinearRegression()),('Gradient Boosting',GradientBoostingRegressor(random_state=SEED))]:
        p=pipeline(REG_NUM,REG_CAT,model); pred,folds=oof(p,X,y,groups); res['regression'].append({'Modèle':nom,**reg_metrics(y,pred)});res['plis'][nom]=folds
        if nom=='Régression linéaire':
            joblib.dump(p.fit(X,y),OUT/'regression.joblib'); pd.DataFrame({'idCirconscription':ml.idCirconscription,'observe':y,'prediction':pred,'residu':y-pred}).to_csv(OUT/'regression_oof.csv',index=False)
    nohist=[x for x in REG_NUM if x!='turnout_2015']; p=pipeline(nohist,REG_CAT,LinearRegression()); pred,_=oof(p,ml[nohist+REG_CAT],y,groups); res['sans_historique']=reg_metrics(y,pred)
    res['repere_intra_commune_R2']=float(r2_score(y,ml.groupby('commune_code').txParticipation.transform('mean')))
    X=ml[CLF_NUM+CLF_CAT]; y=ml.parti_gagnant_4
    for nom,model in [('Référence classe majoritaire',DummyClassifier(strategy='most_frequent')),('Régression logistique',LogisticRegression(max_iter=1000,class_weight='balanced')),('Random Forest',RandomForestClassifier(n_estimators=200,min_samples_leaf=10,class_weight='balanced',random_state=SEED,n_jobs=2))]:
        p=pipeline(CLF_NUM,CLF_CAT,model); pred,folds=oof(p,X,y,groups,True); res['classification'].append({'Modèle':nom,**clf_metrics(y,pred)});res['plis'][nom]=folds
        if nom=='Régression logistique':
            joblib.dump(p.fit(X,y),OUT/'classification.joblib');res['matrice_confusion']=confusion_matrix(y,pred,labels=PARTIS).tolist()
    clusters,scores,sens=construire_clusters(df);clusters.to_csv(OUT/'clusters.csv',index=False);res['silhouettes']=scores;res['sensibilite_clusters']=sens
    # Comparaison structurelle rétrospective, y compris les six villes non appariées.
    num=['nSieges','seats_total','nb_circ'];cat=['region_name','commune_type'];p=pipeline(num,cat,GradientBoostingRegressor(random_state=SEED));pred,_=oof(p,df[num+cat],df.txParticipation,df.commune_code)
    d=df[['idCirconscription','commune_code','commune_name','region_name','province_name','commune_type','txParticipation']].copy();d['attendue']=pred;d['ecart']=d.txParticipation-pred;d.to_csv(OUT/'residus_oof.csv',index=False)
    res['structurelle']=reg_metrics(df.txParticipation,pred)
    res['audit_sources']=audit_sources()
    res['indicateurs']=indicateurs(df)
    res['tests']=tests_stat(df)
    with (OUT/'resultats.json').open('w',encoding='utf-8') as f: json.dump(res,f,ensure_ascii=False,indent=2,allow_nan=False)
    return res

if __name__=='__main__':
    r=entrainer(); print(json.dumps({k:r[k] for k in ['sklearn','regression','classification','silhouettes','audit_sources']},ensure_ascii=False,indent=2))
