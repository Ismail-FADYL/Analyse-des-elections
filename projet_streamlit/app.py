"""Observatoire électoral : interface Streamlit, en français et en lecture seule."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st

sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyse import (charger_donnees, communes_uniques, indicateurs, regions, taille_stratifiee,
                     tests_stat, lire_resultats, OUT, OFFICIEL, TYPES, SOURCES, REG_NUM, REG_CAT, CLF_NUM, CLF_CAT)

st.set_page_config(page_title='Observatoire électoral | Maroc',page_icon='📊',layout='wide',initial_sidebar_state='expanded')
NAVY='#0F172A'; GREEN='#006233'; RED='#C1272D'; GOLD='#D4A373'; SLATE='#64748B'; PALETTE=[GREEN,'#317B85',GOLD,SLATE,'#8E6C8A',RED]
CSS='''<style>
.stApp {background:#F1F5F9;color:#0F172A;}
[data-testid="stHeader"] {background:rgba(241,245,249,.95);}
[data-testid="stSidebar"] {background:#0F172A;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {color:#F8FAFC;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.35rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.25rem .15rem;}
.block-container {max-width:1440px;padding-top:2rem;padding-bottom:3rem;}
[data-testid="stMetric"] {background:#fff;border:1px solid #E2E8F0;border-radius:12px;padding:1rem 1.1rem;min-height:110px;box-shadow:0 2px 8px #0f172a08;}
[data-testid="stMetricValue"] {color:#006233;font-weight:650;letter-spacing:-.045em;font-size:1.9rem;}
[data-testid="stMetricLabel"] {color:#334155;font-size:.85rem;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:#E2E8F0;border-radius:12px;background:white;}
h1,h2,h3 {letter-spacing:-.025em;}
.hero {background:#0F172A;color:#fff;border-radius:14px;padding:1.65rem 2rem;margin-bottom:1.25rem;border-left:6px solid #006233;}
.hero .eyebrow {font-size:.78rem;font-weight:650;letter-spacing:.13em;text-transform:uppercase;color:#D4A373;margin-bottom:.5rem;}
.hero h1 {font-size:2.05rem;color:white;margin:.15rem 0 .5rem;padding:0;line-height:1.2;}
.hero p {font-size:.98rem;color:#CBD5E1;margin:0;max-width:850px;line-height:1.5;}
.sidebar-brand {padding:.7rem 0 1.2rem;border-bottom:1px solid #334155;margin-bottom:1rem;}
.sidebar-brand b {font-size:1.12rem;letter-spacing:.015em;color:white;}
.sidebar-brand small {color:#CBD5E1;display:block;margin-top:.3rem;}
.section-note {font-size:.86rem;color:#64748B;}
@media(max-width:750px){.hero {padding:1.1rem;}.hero h1{font-size:1.5rem;}.block-container{padding-top:1rem;}[data-testid="stMetricValue"]{font-size:1.5rem;}}
</style>'''
st.markdown(CSS,unsafe_allow_html=True)

@st.cache_data(show_spinner='Chargement des données électorales…')
def data(): return charger_donnees()
@st.cache_data(show_spinner=False)
def resultats(): return lire_resultats()
@st.cache_data(show_spinner=False)
def derive(nom): return pd.read_csv(OUT/nom,dtype={'commune_code':str})
@st.cache_resource(show_spinner='Chargement des modèles…')
def modeles():
    return joblib.load(OUT/'regression.joblib'),joblib.load(OUT/'classification.joblib')

def hero(section,title,desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">{section}</div><h1>{title}</h1><p>{desc}</p></div>',unsafe_allow_html=True)

def chart(fig, key, height=360):
    fig.update_layout(template='plotly_white',font=dict(family='Arial, sans-serif',color=NAVY,size=12),paper_bgcolor='white',plot_bgcolor='white',margin=dict(l=15,r=15,t=30,b=15),height=height,legend=dict(orientation='h',y=-.22),colorway=PALETTE)
    st.plotly_chart(fig,use_container_width=True,key=key,config={'displaylogo':False,'responsive':True})

def metric(col,label,value,help=None): col.metric(label,value,help=help)
def pct(v): return f'{v:.1f} %'.replace('.',',') if pd.notna(v) else 'Non disponible'
def num(v): return f'{v:,}'.replace(',',' ')
def table(frame): st.dataframe(frame,use_container_width=True,hide_index=True)
def bar_region(frame,col,label,key):
    a=frame.sort_values(col); fig=px.bar(a,x=col,y='region_name',orientation='h',labels={col:label,'region_name':'Région'},color_discrete_sequence=[GREEN]);fig.update_xaxes(ticksuffix=' %');chart(fig,key,440)

def filtres(df):
    a,b,c=st.columns(3)
    with a: r=st.selectbox('Région',['Toutes']+sorted(df.region_name.unique().tolist()),key='filtre_region')
    f=df if r=='Toutes' else df[df.region_name.eq(r)]
    with b: p=st.selectbox('Province / préfecture',['Toutes']+sorted(f.province_name.unique().tolist()),key=f'province_{r}')
    if p!='Toutes': f=f[f.province_name.eq(p)]
    with c: t=st.selectbox('Type de commune',['Tous']+sorted(f.type_libelle.unique().tolist()),key=f'type_{r}_{p}')
    if t!='Tous': f=f[f.type_libelle.eq(t)]
    return f

def page_accueil(df,res):
    hero('01 / Vue d’ensemble','Observatoire électoral du Maroc','Élections communales 2015–2021 · comprendre la participation, les différences territoriales et les limites des modèles.')
    i=indicateurs(df); a,b,c,d=st.columns(4)
    metric(a,'Communes observées',num(i['communes']));metric(b,'Circonscriptions',num(i['circonscriptions']));metric(c,'Participation moyenne par commune',pct(i['moyenne_commune']),f"Une commune = un poids ; {i['communes_avec_taux']} taux communaux 2021 observés, six manquants exclus.");metric(d,'Taux officiel au soir du scrutin','50,18 %','Annonce du ministère de l’Intérieur du 8 septembre 2021 ; triple scrutin.')
    st.info('Les moyennes de ce jeu de données ne sont pas le taux national. Aucun nombre d’inscrits n’est disponible ; les périmètres et le calcul exact de txParticipation ne sont pas entièrement documentés.')
    a,b=st.columns([1.45,1]);
    with a:
        with st.container(border=True):
            st.subheader('Participation moyenne par commune · régions');bar_region(regions(df),'moyenne_commune','Moyenne communale (%)','home_reg')
    with b:
        with st.container(border=True):
            st.subheader('Distribution des circonscriptions');fig=px.histogram(df,x='participation_circ',nbins=35,labels={'participation_circ':'Participation (%)','count':'Effectif'},color_discrete_sequence=[GREEN]);fig.add_vline(x=50,line_dash='dash',line_color=RED);chart(fig,'home_hist',310)
            st.caption(f"{num(i['sous_50'])} circonscriptions sous 50 % ({pct(i['pct_sous_50'])}). Seuil descriptif, non officiel.")
    st.subheader('Quatre agrégations à ne pas confondre')
    a,b,c,d=st.columns(4);metric(a,'Communes (non pondérée)',pct(i['moyenne_commune']));metric(b,'Circonscriptions (non pondérée)',pct(i['moyenne_circ']));metric(c,'Communes pondérées par sièges',pct(i['ponderee_commune']));metric(d,'Circonscriptions pondérées par sièges',pct(i['ponderee_circ']))
    st.caption(f"Le jeu compte {num(i['communes_rurales'])} communes rurales ({pct(i['pct_communes_rurales'])} de l’effectif). Les moyennes communales excluent les six taux 2021 manquants. Les circonscriptions correspondantes restent incluses dans leurs propres statistiques. Ces pondérations ne remplacent pas une pondération par les inscrits.")

def page_exploration(df,res):
    hero('02 / Exploration','Explorer les territoires','Filtrer les circonscriptions et distinguer les agrégations communales des statistiques par circonscription.')
    f=filtres(df)
    if f.empty: st.warning('Aucune observation pour ces filtres.');return
    i=indicateurs(f); a,b,c,d=st.columns(4);metric(a,'Communes',num(i['communes']));metric(b,'Circonscriptions',num(len(f)));metric(c,'Moyenne par commune',pct(i['moyenne_commune']));metric(d,'Moyenne par circonscription',pct(i['moyenne_circ']))
    a,b=st.columns(2)
    with a:
        with st.container(border=True):
            st.subheader('Distribution par type');chart(px.box(f,x='type_libelle',y='participation_circ',color='type_libelle',labels={'type_libelle':'Type','participation_circ':'Participation (%)'},color_discrete_sequence=PALETTE,points=False),'expl_box')
    with b:
        with st.container(border=True):
            st.subheader('Partis en tête par nombre de voix');p=f.parti_gagnant.value_counts().head(12).rename_axis('Parti').reset_index(name='Circonscriptions');chart(px.bar(p,x='Parti',y='Circonscriptions',color_discrete_sequence=[GREEN]),'expl_partis')
    st.subheader('Taille de circonscription et facteurs de confusion')
    agg=f.groupby('taille').agg(n=('idCirconscription','size'),participation=('participation_circ','mean')).reset_index();table(agg.round(2))
    a,b=st.columns([1.25,1]);
    with a: chart(px.bar(taille_stratifiee(f),x='type_libelle',y='participation',color='taille',barmode='group',hover_data=['n'],labels={'participation':'Participation moyenne (%)','type_libelle':'Type','taille':'Sièges'},color_discrete_sequence=[GREEN,GOLD]),'expl_taille')
    with b: table(taille_stratifiee(f).round(2))
    st.caption('La taille est associée au contexte urbain et à la structure électorale. Les petits effectifs et la dépendance intra-commune limitent les comparaisons. Aucun effet causal du nombre de sièges n’est identifié.')
    with st.expander('Détail des circonscriptions de 3 sièges et plus'):
        table(f[f.nSieges.ge(3)].groupby(['commune_name','province_name']).participation_circ.agg(['size','mean']).reset_index().sort_values('size',ascending=False).round(2))
    st.subheader('Corrélations descriptives'); cols=['participation_circ','nSieges','repPctFemmes','repAge34','repEduSup']; chart(px.imshow(f[cols].corr(),text_auto='.2f',zmin=-1,zmax=1,color_continuous_scale='RdBu_r',aspect='auto'),'expl_corr',365)
    st.caption('Les caractéristiques des élus sont connues après le vote ; elles ne sont pas utilisées dans les modèles prédictifs.')
    st.download_button('Exporter la sélection (CSV dérivé)',f[['commune_name','region_name','province_name','type_libelle','nSieges','participation_circ','parti_gagnant']].to_csv(index=False).encode('utf-8-sig'),file_name='selection_analyse.csv',mime='text/csv')

def page_historique(df,res):
    hero('03 / Historique','Comparer 2015 et 2021','Comparaison appariée sur une seule ligne par commune ; les données imputées sont masquées.')
    c=communes_uniques(df);h=c[c.a_donnees_2015.eq(1)].copy();a,b,d,e=st.columns(4);metric(a,'Communes comparables',num(len(h)));metric(b,'Sans données 2015',num(len(c)-len(h)));metric(d,'Évolution moyenne',f'{h.evolution.mean():+.2f} pts');metric(e,'Même premier parti',pct(100*h.stable.mean()))
    st.warning('Casablanca, Fès, Marrakech, Rabat, Salé et Tanger : données 2015 non comparables. Leur taux communal 2021 est également absent dans le classeur ; seules leurs données 2021 réellement disponibles, dont les taux par circonscription, sont conservées.')
    a,b=st.columns(2)
    with a:
        with st.container(border=True):
            st.subheader('Participation 2015 / 2021');fig=px.scatter(h,x='turnout_2015',y='turnout_pct',hover_name='commune_name',color='type_libelle',labels={'turnout_2015':'2015 (%)','turnout_pct':'2021 (%)','type_libelle':'Type'},color_discrete_sequence=PALETTE,opacity=.65);fig.add_shape(type='line',x0=0,x1=100,y0=0,y1=100,line=dict(color=SLATE,dash='dash'));chart(fig,'hist_scatter')
    with b:
        with st.container(border=True):
            st.subheader('Évolution en points');chart(px.histogram(h,x='evolution',nbins=40,labels={'evolution':'2021 − 2015 (points)'},color_discrete_sequence=[GREEN]),'hist_dist')
    st.subheader('Transitions du premier parti');t=pd.crosstab(h.lead_2015,h.lead_party);chart(px.imshow(t,aspect='auto',color_continuous_scale='Greens',labels={'x':'2021','y':'2015','color':'Communes'}),'hist_trans',420)
    table(c.loc[c.a_donnees_2015.ne(1),['commune_name','region_name','turnout_pct']].rename(columns={'turnout_pct':'Participation 2021 (%)','commune_name':'Commune','region_name':'Région'}).assign(Historique='Non comparable'))

def page_prediction(df,res):
    hero('04 / Modèles','Évaluer les modèles prédictifs','Validation rétrospective 2021 : GroupKFold, cinq plis séparés par commune, prétraitement ajusté dans chaque pli.')
    a,b,c=st.columns(3);metric(a,'Circonscriptions utilisées',num(res['n_ml']));metric(b,'Communes distinctes',num(res['communes_ml']));metric(c,'Plis de validation','5')
    st.caption('Les caractéristiques structurelles de 2021 sont traitées comme des informations préélectorales supposées connues ; leur disponibilité avant le vote n’est pas démontrée par l’archive. Il ne s’agit pas d’une prévision temporelle validée.')
    st.subheader('Régression · participation'); reg=pd.DataFrame(res['regression']);table(reg.round(4));chart(px.bar(reg,x='Modèle',y='R2',color_discrete_sequence=[GREEN],labels={'R2':'R² hors échantillon'}),'pred_reg',300)
    o=derive('regression_oof.csv'); a,b=st.columns(2)
    with a: chart(px.scatter(o,x='observe',y='prediction',opacity=.25,labels={'observe':'Observée (0–1)','prediction':'Prédite (0–1)'},color_discrete_sequence=[GREEN]),'pred_scatter')
    with b: chart(px.histogram(o,x='residu',nbins=45,labels={'residu':'Résidu (observé − prédit)'},color_discrete_sequence=[SLATE]),'pred_error')
    st.caption(f"R² sans turnout_2015 : {res['sans_historique']['R2']:.3f}. Repère descriptif intra-commune : {res['repere_intra_commune_R2']:.3f}, utilisant les résultats 2021 déjà connus ; ce n’est ni une validation ni un plafond théorique.")
    st.subheader('Classification · premier parti');table(pd.DataFrame(res['classification']).round(4));mat=np.array(res['matrice_confusion']);chart(px.imshow(mat,x=res['classes'],y=res['classes'],text_auto=True,color_continuous_scale='Greens',labels={'x':'Classe prédite','y':'Classe observée','color':'Effectif'}),'pred_confusion',380)
    st.caption('F1-macro accorde le même poids aux quatre classes. Le premier parti est le premier par voix, pas nécessairement le seul élu. En cas d’égalité, la cible historique conserve la convention idxmax du dépôt. Les performances modestes interdisent une interprétation déterministe.')
    with st.expander('Résultats détaillés par pli'):
        choix=st.selectbox('Modèle',list(res['plis']),key='pli_modele');table(pd.DataFrame(res['plis'][choix]).round(4))

def choix_commune(c,key):
    d=c.set_index('commune_code');ids=sorted(d.index,key=lambda i:(d.loc[i,'commune_name'],d.loc[i,'province_name'],i));return st.selectbox('Commune',ids,format_func=lambda i:f"{d.loc[i,'commune_name']} · {d.loc[i,'province_name']} ({i})",key=key)

def page_simulateur(df,res):
    hero('05 / Simulation','Simulation rétrospective','Tester des hypothèses sur le contexte de 2021, sans prétendre prévoir un futur scrutin ni mesurer un effet causal.')
    c=communes_uniques(df); code=choix_commune(c,'sim_commune');f=df[df.commune_code.eq(code)];row=f.iloc[0]
    if row.a_donnees_2015!=1: st.warning('Données 2015 non comparables. Les modèles ne sont pas applicables à cette commune.');return
    if sklearn.__version__!=res['sklearn']: st.error(f"Version scikit-learn attendue : {res['sklearn']}. Installez requirements.txt ou réentraînez les modèles.");return
    ident=st.selectbox('Circonscription',f.idCirconscription.tolist(),format_func=str,key=f'circ_{code}');row=f.loc[f.idCirconscription.eq(ident)].iloc[0]
    st.caption(f"Contexte : {row.region_name} · {row.province_name} · {row.type_libelle} · premier parti 2015 : {row.lead_2015}")
    with st.form('simulation'):
        a,b,c=st.columns(3);a.metric('Sièges de la circonscription',num(int(row.nSieges)));b.metric('Sièges de la commune',num(int(row.seats_total)));c.metric('Nb. circonscriptions (idCommune)',num(int(row.nb_circ)))
        h=st.slider('Participation 2015 hypothétique (%)',0.0,100.0,float(row.turnout_2015),.01,key=f'hist_{code}_{ident}');st.caption(f"Valeur historique observée : {pct(row.turnout_2015)}. Modifier ce paramètre ne démontre pas de relation causale.");submit=st.form_submit_button('Calculer la simulation',type='primary')
    if submit:
        reg,clf=modeles();x=pd.DataFrame([{k:row[k] for k in set(REG_NUM+REG_CAT+CLF_NUM+CLF_CAT)}]);x['turnout_2015']=h; p=float(reg.predict(x[REG_NUM+REG_CAT])[0])*100;proba=clf.predict_proba(x[CLF_NUM+CLF_CAT])[0]
        a,b=st.columns(2);metric(a,'Participation estimée (non calibrée)',pct(p));metric(b,'Participation observée 2021',pct(row.participation_circ));
        if not 0<=p<=100: st.warning('Extrapolation hors intervalle physique ; résultat à ne pas interpréter comme un taux valide.')
        pp=pd.DataFrame({'Classe':clf.classes_,'Probabilité (%)':proba*100});chart(px.bar(pp,x='Classe',y='Probabilité (%)',color_discrete_sequence=[GREEN]),'sim_prob',320)
        st.caption('Probabilités de modèle, non garanties et non calibrées. Démonstration académique, pas une recommandation électorale.')

def page_typologie(df,res):
    hero('06 / Typologie','Une grille de lecture des communes','K-means exploratoire sur les communes appariées. Les profils décrivent les données, ils ne constituent pas des catégories naturelles.')
    k=derive('clusters.csv');s=pd.DataFrame(res['silhouettes']);a,b,c=st.columns(3);metric(a,'Communes classées',num(len(k)));metric(b,'Profils retenus','4');metric(c,'Silhouette k=4',f"{s.loc[s.k.eq(4),'silhouette'].iloc[0]:.3f}")
    p=k.groupby('cluster_nom').agg(communes=('commune_code','size'),participation=('participation_2021','mean'),evolution=('evolution','mean'),marge=('marge','mean'),stable_pct=('stable',lambda x:x.mean()*100)).reset_index()
    st.subheader('Fiches des profils'); cols=st.columns(2)
    for j,(_,r) in enumerate(p.iterrows()):
        with cols[j%2]:
            with st.container(border=True):
                st.markdown('**'+r.cluster_nom+'**');st.write(f"{num(int(r.communes))} communes · participation {pct(r.participation)} · évolution {r.evolution:+.1f} pts · marge {r.marge:.1f} pts · stabilité {pct(r.stable_pct)}")
    a,b=st.columns(2)
    with a: chart(px.scatter(k,x='ACP1',y='ACP2',color='cluster_nom',hover_name='commune_name',opacity=.7,color_discrete_sequence=PALETTE,labels={'cluster_nom':'Profil'}),'cluster_pca',420)
    with b: chart(px.line(s,x='k',y='silhouette',markers=True,color_discrete_sequence=[GREEN]),'cluster_sil',350)
    st.caption(f"k=4 privilégié pour la lisibilité. Silhouette sans stable : {res['sensibilite_clusters']['silhouette_sans_stable']:.3f} ; indice de Rand ajusté entre les partitions : {res['sensibilite_clusters']['ari']:.3f}. La variable stable peut structurer fortement la séparation.")
    st.subheader('Trouver une commune');c=communes_uniques(df);code=choix_commune(c,'typ_commune');r=c[c.commune_code.eq(code)].iloc[0];q=k[k.commune_code.eq(code)];a,b,d=st.columns(3);metric(a,'2021',pct(r.turnout_pct));metric(b,'2015',pct(r.turnout_2015) if pd.notna(r.turnout_2015) else 'Non comparable');metric(d,'Évolution',f'{r.evolution:+.2f} pts' if pd.notna(r.evolution) else '—')
    if q.empty: st.warning('Non classée : historique 2015 non disponible.');return
    st.write(f"**{q.iloc[0].cluster_nom}** · {r.region_name} · {r.province_name}");st.write(f"Premier parti 2015 : {r.lead_2015} ; 2021 : {r.lead_party}.")

def page_tests(df,res):
    hero('07 / Inférence','Tests statistiques','Une observation par commune, avec exclusion des taux communaux manquants selon le test. Les hypothèses et les effectifs sont explicites.')
    t=tests_stat(df);a,b,c=st.columns(3);metric(a,'Moyenne communale',pct(t['mean']));metric(b,'IC t à 95 %',f"{t['ic'][0]:.1f}–{t['ic'][1]:.1f} %");metric(c,'Paires historiques',num(t['paired']))
    st.caption('IC indicatif sous hypothèses d’échantillonnage et d’indépendance ; ce jeu est proche d’un recensement des communes. Dépendances spatiales possibles.')
    for x in t['tests']:
        with st.container(border=True):
            st.markdown('**'+x['Test']+'**');st.write(f"H₀ : {x['H0']} · n = {num(x['n'])} · statistique = {x['Statistique']:.3f} · p = {x['p-value']:.3g}.");st.write(x['Effet / précision']);st.caption('Rejet de H₀ au seuil indicatif de 5 %.' if x['p-value']<.05 else 'Pas de rejet de H₀ au seuil indicatif de 5 %.')
    st.info('Tests exploratoires non corrigés pour comparaisons multiples. Aucun test ne démontre une causalité. Comparaison de taille de circonscription traitée descriptivement pour éviter la pseudo-réplication.')

def page_prescriptive(df,res):
    hero('08 / Diagnostic','Analyse prescriptive · diagnostic descriptif','Observer la participation inférieure à un seuil et les écarts à une référence statistique, sans cibler des électeurs ni établir de recommandations partisanes.')
    low=df[df.sous_50];a,b,c=st.columns(3);metric(a,'Circonscriptions sous 50 %',num(len(low)));metric(b,'Part du jeu',pct(100*len(low)/len(df)));metric(c,'Moyenne de ces circonscriptions',pct(low.participation_circ.mean()))
    a,b=st.columns([1.3,1]);
    with a: st.subheader('Part sous 50 % par région');bar_region(regions(df),'pct_sous_50','Circonscriptions sous 50 % (%)','low_reg')
    with b:
        st.subheader('Répartition par type');tt=low.groupby('type_libelle').size().reset_index(name='Effectif');chart(px.bar(tt,x='type_libelle',y='Effectif',labels={'type_libelle':'Type'},color_discrete_sequence=[GREEN]),'low_type');table(tt)
    st.subheader('Écarts hors échantillon à la référence structurelle');d=derive('residus_oof.csv');r=d.groupby('region_name').agg(n=('idCirconscription','size'),residu_moyen=('ecart','mean')).reset_index();r['residu_moyen']*=100;table(r.round(2));st.caption('La région est une variable du modèle : les écarts régionaux moyens ne constituent pas un classement de priorité. Les résidus hors échantillon sont des écarts à un modèle, pas des causes.')
    com=d.groupby(['commune_code','commune_name','region_name']).agg(n=('idCirconscription','size'),participation=('txParticipation','mean'),attendue=('attendue','mean'),ecart=('ecart','mean')).reset_index();st.subheader('Distribution des résidus moyens par commune');chart(px.histogram(com,x='ecart',nbins=40,labels={'ecart':'Résidu moyen (fraction)'},color_discrete_sequence=[SLATE]),'low_res')
    with st.expander('Consulter un écart à titre descriptif'):
        code=choix_commune(communes_uniques(df),'res_commune');one=com[com.commune_code.eq(code)].copy();one[['participation','attendue','ecart']]*=100;table(one.round(2))
    st.subheader('Scénario arithmétique, non prédictif');seuil=st.slider('Seuil hypothétique (%)',30,70,50);s=df.loc[df.participation_circ.lt(seuil),'participation_circ'];st.write(f"{num(len(s))} circonscriptions sont sous {seuil} %. Écart moyen au seuil : {seuil-s.mean():.2f} points." if len(s) else 'Aucune circonscription sous ce seuil.');st.caption('Simple différence seuil − moyenne observée, sans modèle causal. Aucun nombre d’électeurs ne peut être déduit en l’absence d’inscrits.')

def page_methode(df,res):
    hero('09 / Méthodologie','Sources, méthode et limites','Traçabilité des données, unités statistiques, validations et reproductibilité.')
    st.subheader('Provenance et fusion');st.write('Tafra / elections.ma (circonscriptions 2021, CC BY 4.0) et classeur fourni des communes 2015–2021. Fusion many-to-one sur idCommune, après éclatement des identifiants regroupés. Les analyses utilisent le CSV historique vérifié ; les fichiers originaux restent inchangés.')
    st.json(res['audit_sources'],expanded=False)
    st.subheader('Limites à retenir');st.markdown('''- Le taux officiel de 50,18 % est celui annoncé le 8 septembre 2021 pour le triple scrutin. À Dakhla : 58,30 % officiels, contre une moyenne par circonscription d’environ 82 % dans le jeu. Les périmètres ne sont pas directement comparables.
- Le dictionnaire définit `txParticipation` comme « taux de participation », sans dénominateur explicite. `nInscrits` est entièrement vide ; impossible de reconstruire le taux national.
- Deux taux hors intervalle ont été écartés dans le jeu analytique historique ; les observations restent dans les sources.
- Les six grandes villes sans appariement sont exclues des comparaisons historiques, des modèles historiques et de la typologie, ainsi que des moyennes communales 2021 (taux imputé à 70,89 % dans le CSV). Leurs taux par circonscription 2021 restent inclus dans les descriptions de circonscription.
- Les modèles ont été évalués par groupes de communes, pas par année. Variables structurelles supposées connues avant le vote ; aucune validation temporelle. Les caractéristiques des élus et les résultats 2021 ne servent pas de prédicteurs.
- Les profils K-means sont exploratoires ; la silhouette et la sensibilité à `stable` doivent être présentées.
- Pas de causalité, pas de calcul du nombre d’électeurs à mobiliser, pas de données géographiques fiables pour une carte. Les catégories de partis sont agrégées.
''')
    st.subheader('Sources officielles relayées dans la presse');
    for title,url in SOURCES: st.markdown(f'[{title}]({url})')
    st.caption(f"Modèles générés avec scikit-learn {res['sklearn']}. Voir README.md, VALIDATION.md et SHA256_ORIGINAUX.json pour les instructions et contrôles.")

PAGES={'Tableau de bord':page_accueil,'Exploration':page_exploration,'Comparaison 2015–2021':page_historique,'Modèles prédictifs':page_prediction,'Simulateur':page_simulateur,'Typologie':page_typologie,'Tests statistiques':page_tests,'Analyse prescriptive':page_prescriptive,'Méthodologie et limites':page_methode}

def main():
    st.sidebar.markdown('<div class="sidebar-brand"><b>OBSERVATOIRE ÉLECTORAL</b><small>Maroc · Communales 2015–2021</small></div>',unsafe_allow_html=True)
    st.sidebar.caption('NAVIGATION')
    page=st.sidebar.radio('Navigation',list(PAGES),label_visibility='collapsed',key='page')
    st.sidebar.divider();st.sidebar.caption('Projet universitaire · Data Science\n\nAnalyse historique, descriptive et non partisane.')
    try: df=data();res=resultats()
    except (FileNotFoundError,ValueError,OSError) as e:
        st.error(f'Chargement impossible : {e}. Depuis la racine, exécutez python projet_streamlit/entrainement.py.');return
    PAGES[page](df,res)
    st.divider();st.caption('Observatoire électoral · Données historiques 2015–2021 · Méthodes et sources disponibles dans l’onglet dédié.')

if __name__=='__main__': main()
