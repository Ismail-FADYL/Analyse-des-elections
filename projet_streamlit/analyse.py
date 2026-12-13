"""Couche analytique partagee par le notebook et Streamlit. Sources en lecture seule."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'projet_streamlit'
OUT = APP / 'artefacts_v2'
OFFICIEL = 50.18
# Taux communaux 2021 absents dans le classeur source, contrôlés par audit_sources.
COMMUNES_SANS_TAUX_2021 = {'06.141.00.01','03.231.00.01','07.351.00.01','04.421.00.01','04.441.00.01','01.511.00.01'}
TYPES = {'R': 'Rurale (R)', 'M': 'Municipalité (M)', 'H': 'Urbaine (H)', 'Pre': 'Autre catégorie (Pre)'}
REG_NUM = ['nSieges', 'turnout_2015', 'seats_total', 'nb_circ']
REG_CAT = ['region_name', 'commune_type', 'province_name']
CLF_NUM = ['nSieges', 'turnout_2015']
CLF_CAT = ['region_name', 'commune_type', 'lead_2015_4']
PARTIS = ['Autres', 'PAM', 'PI', 'RNI']
FEATURES_CLUSTER = ['participation_2021', 'evolution', 'marge', 'fragmentation', 'log_sieges', 'stable']
SOURCES = [
 ('Hespress, 8 septembre 2021', 'https://fr.hespress.com/223506-elections-2021-un-taux-de-participation-de-5018.html'),
 ('SNRTnews, 8 septembre 2021', 'https://snrtnews.com/fr/article/elections-un-taux-de-participation-encourageant-aux-regions-du-sud'),
]

def charger_donnees():
    df = pd.read_csv(APP / 'donnees_streamlit.csv', low_memory=False, dtype={'commune_code': str})
    df = df.copy()
    absent = df['a_donnees_2015'].ne(1)
    for col in ['turnout_2015', 'lead_2015', 'lead_2015_4', 'cluster', 'cluster_nom']:
        df.loc[absent, col] = np.nan
    df.loc[df.commune_code.isin(COMMUNES_SANS_TAUX_2021), 'turnout_pct'] = np.nan
    df['type_libelle'] = df['commune_type'].map(TYPES).fillna(df['commune_type'])
    df['participation_circ'] = df['txParticipation'] * 100
    df['taille'] = np.where(df['nSieges'] >= 3, '3 sièges et plus', '1–2 sièges')
    df['sous_50'] = df['txParticipation'] < .5
    return df

def communes_uniques(df):
    cols = ['commune_code', 'commune_name', 'region_name', 'province_name', 'commune_type', 'type_libelle', 'turnout_pct', 'turnout_2015', 'lead_party', 'lead_2015', 'a_donnees_2015', 'seats_total']
    c = df[cols].drop_duplicates('commune_code').copy()
    c['evolution'] = c['turnout_pct'] - c['turnout_2015']
    c['stable'] = np.where(c['a_donnees_2015'].eq(1), c['lead_party'].eq(c['lead_2015']).astype(float), np.nan)
    return c

def ponderee(values, weights):
    ok = values.notna() & weights.notna() & weights.gt(0)
    return float(np.average(values[ok], weights=weights[ok])) if ok.any() else np.nan

def indicateurs(df):
    c = communes_uniques(df)
    return {'circonscriptions': len(df), 'communes': len(c), 'regions': c.region_name.nunique(),
            'communes_avec_taux': int(c.turnout_pct.notna().sum()), 'moyenne_commune': c.turnout_pct.mean(), 'moyenne_circ': df.participation_circ.mean(),
            'ponderee_commune': ponderee(c.turnout_pct,c.seats_total),
            'ponderee_circ': ponderee(df.participation_circ,df.nSieges),
            'communes_rurales': int(c.commune_type.eq('R').sum()),
            'pct_communes_rurales': c.commune_type.eq('R').mean()*100,
            'sans_2015_circ': int(df.a_donnees_2015.ne(1).sum()),
            'sans_2015_communes': int(c.a_donnees_2015.ne(1).sum()),
            'sous_50': int(df.sous_50.sum()), 'pct_sous_50': df.sous_50.mean()*100}

def regions(df):
    c = communes_uniques(df)
    a = df.groupby('region_name').agg(circonscriptions=('idCirconscription','size'), moyenne_circ=('participation_circ','mean'), sous_50=('sous_50','sum'), pct_sous_50=('sous_50','mean'))
    a['pct_sous_50'] *= 100
    a = a.join(c.groupby('region_name').agg(communes=('commune_code','size'), moyenne_commune=('turnout_pct','mean'), communes_avec_taux=('turnout_pct','count')))
    return a.reset_index()

def taille_stratifiee(df):
    return df.groupby(['type_libelle','taille'], observed=True).agg(n=('idCirconscription','size'), participation=('participation_circ','mean')).reset_index()

def tests_stat(df):
    c = communes_uniques(df)
    t = c.turnout_pct.dropna()
    hist = c[c.a_donnees_2015.eq(1)].dropna(subset=['turnout_2015','turnout_pct'])
    rural = c.loc[c.commune_type.eq('R'),'turnout_pct'].dropna()
    urbain = c.loc[c.commune_type.isin(['H','M']),'turnout_pct'].dropna()
    out = []
    def ajouter(nom, res, n, effet, h0):
        out.append({'Test':nom,'Statistique':float(res[0]),'p-value':float(res[1]),'n':int(n),'Effet / précision':effet,'H0':h0})
    groups=[g.turnout_pct.dropna() for _,g in c.groupby('region_name')]
    if len(groups)>1:
        res=stats.kruskal(*groups); ajouter('Kruskal-Wallis (régions)',res,len(t),f'{len(groups)} régions','Distributions identiques')
    if len(rural) and len(urbain):
        res=stats.mannwhitneyu(rural,urbain,alternative='two-sided'); ajouter('Mann-Whitney (R vs H/M)',res,len(rural)+len(urbain),f'rang bisérial = {2*res.statistic/(len(rural)*len(urbain))-1:.3f}','Distributions identiques')
    tab=pd.crosstab(c.region_name,c.lead_party.where(c.lead_party.isin(PARTIS[1:]),'Autres'))
    if min(tab.shape)>1:
        chi,p,ddl,exp=stats.chi2_contingency(tab); v=np.sqrt(chi/(tab.values.sum()*(min(tab.shape)-1))); ajouter('Khi-deux (région × premier parti)',(chi,p),tab.values.sum(),f'V de Cramér = {v:.3f} ; {100*(exp<5).mean():.1f}% cellules attendues < 5','Indépendance')
    if len(hist) and (hist.evolution!=0).any():
        res=stats.wilcoxon(hist.turnout_2015,hist.turnout_pct); ajouter('Wilcoxon (2015–2021)',res,len(hist),f'médiane Δ = {hist.evolution.median():.2f} points','Différences symétriques centrées sur 0')
    ic=stats.t.interval(.95,len(t)-1,loc=t.mean(),scale=stats.sem(t)) if len(t)>1 else (np.nan,np.nan)
    return {'n':len(t),'mean':float(t.mean()),'ic':[float(x) for x in ic], 'tests':out,'paired':len(hist)}

def construire_clusters(df):
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    from sklearn.decomposition import PCA
    c=communes_uniques(df).set_index('commune_code')
    partis=[x[5:] for x in df if x.startswith('part_')]
    voix=df.groupby('commune_code')[partis].sum()
    parts=voix.div(voix.sum(axis=1),axis=0)
    tri=np.sort(parts.values,axis=1)[:,::-1]
    c['marge']=pd.Series((tri[:,0]-tri[:,1])*100,index=parts.index)
    c['fragmentation']=1-(parts**2).sum(axis=1)
    c['log_sieges']=np.log(c.seats_total)
    c['participation_2021']=c.turnout_pct
    c=c[c.a_donnees_2015.eq(1)].dropna(subset=FEATURES_CLUSTER).copy()
    Z=StandardScaler().fit_transform(c[FEATURES_CLUSTER]); scores=[]
    for k in range(3,7):
        labels=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(Z)
        scores.append({'k':k,'silhouette':float(silhouette_score(Z,labels))})
        if k==4: c['cluster']=labels
    Z2=StandardScaler().fit_transform(c[[f for f in FEATURES_CLUSTER if f!='stable']]); lab2=KMeans(n_clusters=4,n_init=10,random_state=42).fit_predict(Z2)
    sens={'silhouette_sans_stable':float(silhouette_score(Z2,lab2)),'ari':float(adjusted_rand_score(c.cluster,lab2))}
    profils=c.groupby('cluster')[FEATURES_CLUSTER].mean()
    noms={}
    for idx,row in profils.iterrows():
        noms[idx]='Participation faible' if row.participation_2021<55 else ('Marge élevée' if row.marge>35 else ('Compétitives stables' if row.stable>.5 else 'Compétitives volatiles'))
    c['cluster_nom']=c.cluster.map(lambda k:f'Profil {k+1} · {noms[k]}')
    coords=PCA(n_components=2,random_state=42).fit_transform(Z); c['ACP1'],c['ACP2']=coords.T
    return c.reset_index(),scores,sens

def lire_resultats():
    with (OUT/'resultats.json').open(encoding='utf-8') as f: return json.load(f)

def audit_sources():
    """Rejoue l'appariement à partir des deux sources Excel sans écrire les originaux."""
    cir=pd.read_excel(ROOT/'communes-elections-2021-circonscription-1-0.xlsx',sheet_name='données')
    com=pd.read_excel(ROOT/'dataset_elections_maroc_complet.xlsx',sheet_name='06_Communes_2015_2021')
    hist=com.loc[com.year.eq(2015),['idCommune','turnout_pct','lead_party']].rename(columns={'turnout_pct':'turnout_2015','lead_party':'lead_2015'}).copy()
    c21=com[com.year.eq(2021)].copy()
    for t in (hist,c21): t['idCommune']=t.idCommune.astype(str).str.strip()
    c21=c21.merge(hist,on='idCommune',how='left',validate='one_to_one')
    c21['idCommune']=c21.idCommune.str.split(','); c21=c21.explode('idCommune'); c21.idCommune=c21.idCommune.astype(int)
    cir.idCommune=cir.idCommune.astype(int)
    fusion=cir.merge(c21,on='idCommune',how='left',validate='many_to_one',indicator=True,suffixes=('_circ','_commune'))
    valid=fusion[fusion.txParticipation.between(0,1)].copy()
    missing_2021=valid.loc[valid.turnout_pct.isna(), 'commune_code'].astype(str)
    assert set(missing_2021)==COMMUNES_SANS_TAUX_2021
    valid.loc[valid.turnout_2015.isna(),'lead_2015']=np.nan
    csv=charger_donnees()
    check=valid[['idCirconscription','txParticipation','turnout_2015','turnout_pct','lead_party','lead_2015','commune_code']].merge(csv[['idCirconscription','txParticipation','turnout_2015','turnout_pct','lead_party','lead_2015','commune_code']],on='idCirconscription',suffixes=('_source','_csv'),validate='one_to_one')
    return {'lignes_brutes':len(cir),'communes_source_2021':int(com.year.eq(2021).sum()),'inscrits_renseignes':int(cir.nInscrits.notna().sum()),'circonscriptions_sans_taux_communal_2021':len(missing_2021),'communes_sans_taux_communal_2021':int(missing_2021.nunique()),'appariement':fusion['_merge'].value_counts().to_dict(),'taux_hors_intervalle':int((~fusion.txParticipation.between(0,1)).sum()),'lignes_valides':len(valid),'lignes_verifiees_csv':len(check),'taux_circ_identiques':bool(np.allclose(check.txParticipation_source,check.txParticipation_csv,equal_nan=True)),'historique_identique':bool(np.allclose(check.turnout_2015_source,check.turnout_2015_csv,equal_nan=True)), 'taux_communes_identiques':bool(np.allclose(check.turnout_pct_source,check.turnout_pct_csv,equal_nan=True)), 'premiers_partis_2021_identiques':bool(check.lead_party_source.fillna('').eq(check.lead_party_csv.fillna('')).all()), 'premiers_partis_2015_identiques':bool(check.lead_2015_source.fillna('').eq(check.lead_2015_csv.fillna('')).all()), 'codes_communes_identiques':bool(check.commune_code_source.astype(str).eq(check.commune_code_csv.astype(str)).all())}
