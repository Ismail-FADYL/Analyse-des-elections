"""
Application Streamlit : élections communales 2021 au Maroc
Lancer avec :  streamlit run app.py

Elle utilise uniquement les fichiers créés par la section 9 du notebook
(dossier « projet_streamlit ») : modèles, données, tableaux et configuration.
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy import stats

# ----------------------------------------------------------------------------
# Configuration générale
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Élections communales 2021 – Maroc",
                   page_icon="🗳️", layout="wide")
sns.set_theme(style="whitegrid")

ICI = Path(__file__).resolve().parent
# app.py peut être placé à côté du dossier « projet_streamlit » ou dedans
DOSSIER = ICI if (ICI / "config_streamlit.json").exists() else ICI / "projet_streamlit"

TYPES = {"R": "Rurale (R)", "M": "Municipalité (M)", "H": "Urbaine (H)"}
PARTIS_4 = ["RNI", "PAM", "PI", "Autres"]
CODES_PARTIS = [
    "AFG", "AHD", "FFD", "MDS", "MP", "NEO", "PA", "PAM", "PAN", "PCS", "PDI", "PDN",
    "PE", "PE2", "PEDD", "PI", "PJD", "PLJS", "PML1", "PPS", "PRD", "PRV", "PSD", "PSU",
    "PUD", "PVM", "RNI", "SAP", "SAP2", "SAP3", "UC", "UMD", "USFP",
]
COLONNES = {
    "txParticipation", "nSieges", "nb_circ", "turnout_2015", "seats_total", "turnout_pct",
    "region_name", "province_name", "commune_name", "commune_type", "commune_code",
    "parti_gagnant", "parti_gagnant_4", "lead_2015", "lead_2015_4", "lead_party",
    "cluster_nom", "cluster", "repPctFemmes", "repAge34", "repEduSup", "idCirconscription",
}


def libelle_type(code):
    return TYPES.get(code, code)


def afficher(fig):
    st.pyplot(fig)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Chargement (mis en cache)
# ----------------------------------------------------------------------------
@st.cache_data
def charger_config():
    with open(DOSSIER / "config_streamlit.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def charger_donnees():
    df = pd.read_csv(DOSSIER / "donnees_streamlit.csv",
                     usecols=lambda c: c in COLONNES or c in CODES_PARTIS)
    return df


@st.cache_data
def construire_communes(df):
    """Une ligne par commune, avec marge et fragmentation (comme dans le notebook)."""
    partis = [p for p in CODES_PARTIS if p in df.columns]
    com = df.groupby("commune_code").agg(
        commune_name=("commune_name", "first"),
        region_name=("region_name", "first"),
        commune_type=("commune_type", "first"),
        participation_2021=("turnout_pct", "first"),
        participation_2015=("turnout_2015", "first"),
        sieges=("seats_total", "first"),
        gagnant_2015=("lead_2015", "first"),
        gagnant_2021=("lead_party", "first"),
        cluster_nom=("cluster_nom", "first"),
        nb_circ=("nb_circ", "first"),
    )
    if partis:
        voix = df.groupby("commune_code")[partis].sum()
        parts = voix.div(voix.sum(axis=1), axis=0)
        tri = np.sort(parts.values, axis=1)[:, ::-1]
        com["marge"] = (tri[:, 0] - tri[:, 1]) * 100
        com["fragmentation"] = 1 - (parts ** 2).sum(axis=1)
    com["evolution"] = com["participation_2021"] - com["participation_2015"]
    com["stable"] = (com["gagnant_2015"] == com["gagnant_2021"]).astype(int)
    return com.reset_index()


@st.cache_resource
def charger_modeles():
    return (joblib.load(DOSSIER / "modele_regression.joblib"),
            joblib.load(DOSSIER / "modele_classification.joblib"))


@st.cache_data
def charger_csv(nom):
    chemin = DOSSIER / nom
    return pd.read_csv(chemin) if chemin.exists() else None


# Vérification des fichiers
manquants = [n for n in ["config_streamlit.json", "donnees_streamlit.csv",
                         "modele_regression.joblib", "modele_classification.joblib"]
             if not (DOSSIER / n).exists()]
if manquants:
    st.error(f"Fichiers introuvables dans « {DOSSIER} » : {', '.join(manquants)}. "
             "Exécutez d'abord le notebook jusqu'à la section 9.")
    st.stop()

cfg = charger_config()
df = charger_donnees()
communes = construire_communes(df)
modele_reg, modele_clf = charger_modeles()


# ----------------------------------------------------------------------------
# Page 1 : Accueil
# ----------------------------------------------------------------------------
def page_accueil():
    st.title("🗳️ Élections communales 2021 au Maroc")
    st.markdown("**Question :** qu'est-ce qui explique la participation et le choix du "
                "parti gagnant dans les communes marocaines ?")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Circonscriptions", f"{len(df):,}".replace(",", " "))
    c2.metric("Communes", f"{len(communes):,}".replace(",", " "))
    c3.metric("Participation moyenne (communes)", f"{communes['participation_2021'].mean():.1f} %")
    c4.metric("Régions", df["region_name"].nunique())

    st.divider()
    g, d = st.columns(2)
    with g:
        st.subheader("Ce que contient l'application")
        st.markdown(
            "- **Exploration** : graphiques filtrables par région et type de commune\n"
            "- **Simulateur** : prédire la participation et le parti gagnant\n"
            "- **Typologie** : 4 profils de communes (clustering)\n"
            "- **Tests statistiques** : intervalles de confiance et tests d'hypothèses\n"
            "- **Mobilisation** : où concentrer les actions pour faire voter davantage\n"
            "- **Méthode** : données, modèles, scores et limites"
        )
    with d:
        st.subheader("Repères")
        reg = df.groupby("region_name")["txParticipation"].mean().sort_values()
        rural = communes.loc[communes["commune_type"] == "R", "participation_2021"].mean()
        urbain = communes.loc[communes["commune_type"].isin(["M", "H"]), "participation_2021"].mean()
        top = df["parti_gagnant"].value_counts(normalize=True).head(3) * 100
        st.markdown(
            f"- Participation la plus forte : **{reg.index[-1]}** ({reg.iloc[-1] * 100:.0f} %)\n"
            f"- Participation la plus faible : **{reg.index[0]}** ({reg.iloc[0] * 100:.0f} %)\n"
            f"- Rural : **{rural:.1f} %**, urbain : **{urbain:.1f} %**\n"
            f"- Partis les plus gagnants : "
            + ", ".join(f"**{p}** ({v:.0f} %)" for p, v in top.items())
        )

    st.info("Données : résultats par circonscription (Tafra / elections.ma) fusionnés avec un "
            "dataset consolidé et complétés par les résultats de 2015. "
            "Une ligne = une circonscription.")


# ----------------------------------------------------------------------------
# Page 2 : Exploration
# ----------------------------------------------------------------------------
def page_exploration():
    st.title("📊 Exploration des données")

    f1, f2 = st.columns(2)
    regions = f1.multiselect("Régions", cfg["regions"], default=cfg["regions"])
    types = f2.multiselect("Types de commune", cfg["types_commune"],
                           default=cfg["types_commune"], format_func=libelle_type)
    d = df[df["region_name"].isin(regions) & df["commune_type"].isin(types)]
    if d.empty:
        st.warning("Aucune circonscription pour ce filtre.")
        return

    k1, k2, k3 = st.columns(3)
    k1.metric("Circonscriptions", f"{len(d):,}".replace(",", " "))
    k2.metric("Participation moyenne", f"{d['txParticipation'].mean() * 100:.1f} %")
    k3.metric("Parti le plus gagnant", d["parti_gagnant"].mode().iloc[0])

    t1, t2, t3, t4, t5 = st.tabs(["Distribution", "Régions", "Types de commune",
                                  "Partis", "Corrélations"])
    with t1:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(d["txParticipation"], bins=30, kde=True, ax=ax)
        ax.set_xlabel("Participation (0 à 1)"); ax.set_ylabel("Circonscriptions")
        ax.set_title("Distribution du taux de participation")
        afficher(fig)
    with t2:
        ordre = d.groupby("region_name")["txParticipation"].median().sort_values().index
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.boxplot(data=d, x="txParticipation", y="region_name", order=ordre, ax=ax)
        ax.set_xlabel("Participation (0 à 1)"); ax.set_ylabel("")
        ax.set_title("Participation par région (triée par médiane)")
        afficher(fig)
        st.dataframe(d.groupby("region_name")["txParticipation"]
                     .agg(moyenne="mean", mediane="median", circonscriptions="count")
                     .round(3).sort_values("moyenne", ascending=False))
    with t3:
        fig, ax = plt.subplots(figsize=(7, 4))
        ordre = [t for t in ["R", "M", "H"] if t in d["commune_type"].unique()]
        sns.boxplot(data=d, x="commune_type", y="txParticipation", order=ordre, ax=ax)
        ax.set_xlabel("Type (R = rurale, M = municipalité, H = urbaine)")
        ax.set_ylabel("Participation (0 à 1)")
        ax.set_title("Participation par type de commune")
        afficher(fig)
    with t4:
        a, b = st.columns(2)
        with a:
            gag = d["parti_gagnant"].value_counts().head(8)
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.barplot(x=gag.index, y=gag.values, ax=ax)
            ax.set_title("Circonscriptions gagnées (top 8)")
            ax.set_xlabel(""); ax.set_ylabel("Circonscriptions")
            afficher(fig)
        with b:
            tab = pd.crosstab(d["region_name"], d["parti_gagnant_4"], normalize="index") * 100
            fig, ax = plt.subplots(figsize=(6, 4))
            tab.plot(kind="barh", stacked=True, colormap="Set2", ax=ax)
            ax.set_xlabel("% de circonscriptions"); ax.set_ylabel("")
            ax.set_title("Parti gagnant par région")
            ax.legend(title="Parti", bbox_to_anchor=(1, 1), fontsize=8)
            afficher(fig)
    with t5:
        a, b = st.columns(2)
        with a:
            cols = [c for c in ["txParticipation", "nSieges", "repPctFemmes", "repAge34", "repEduSup"]
                    if c in d.columns]
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            sns.heatmap(d[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
            ax.set_title("Corrélations")
            afficher(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            sns.scatterplot(data=d.sample(min(len(d), 5000), random_state=1), x="nSieges",
                            y="txParticipation", hue="commune_type", alpha=0.35, ax=ax)
            ax.set_xscale("log")
            ax.set_xlabel("Nombre de sièges (échelle log)"); ax.set_ylabel("Participation")
            ax.set_title("Participation selon le nombre de sièges")
            afficher(fig)


# ----------------------------------------------------------------------------
# Page 3 : Simulateur (régression + classification)
# ----------------------------------------------------------------------------
def init_simulateur():
    med = cfg["valeurs_mediane"]
    defauts = {
        "s_region": cfg["regions"][0],
        "s_type": "R",
        "s_sieges": 1,
        "s_seats_total": int(med.get("seats_total", 15)),
        "s_nb_circ": int(med.get("nb_circ", 13)),
        "s_t2015": float(med.get("turnout_2015", 68.0)),
        "s_lead": "RNI",
    }
    for k, v in defauts.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("s_province", cfg["provinces_par_region"][st.session_state["s_region"]][0])
    st.session_state.setdefault("s_preset", None)


def appliquer_preset():
    """Pré-remplit le formulaire avec les caractéristiques d'une commune existante."""
    code = st.session_state["s_preset"]
    if code is None:
        return
    lignes = df[df["commune_code"] == code]
    r = lignes.iloc[0]
    st.session_state["s_region"] = r["region_name"]
    st.session_state["s_province"] = r["province_name"]
    st.session_state["s_type"] = r["commune_type"]
    st.session_state["s_sieges"] = int(lignes["nSieges"].median())
    st.session_state["s_seats_total"] = int(r["seats_total"])
    st.session_state["s_nb_circ"] = int(r["nb_circ"])
    st.session_state["s_t2015"] = float(np.clip(r["turnout_2015"], 0, 100))
    lead = r["lead_2015_4"]
    st.session_state["s_lead"] = lead if lead in PARTIS_4 else "Autres"


def page_simulateur():
    st.title("🔮 Simulateur")
    st.caption("Décrivez une circonscription : le modèle estime sa participation (régression "
               "linéaire) et le parti qui a le plus de chances de gagner (régression logistique). "
               "Seules des informations connues avant le scrutin sont utilisées.")
    init_simulateur()

    codes = [None] + communes.sort_values("commune_name")["commune_code"].tolist()
    noms = communes.set_index("commune_code").apply(
        lambda r: f"{r['commune_name']} — {r['region_name']}", axis=1).to_dict()

    gauche, droite = st.columns([1, 1.3], gap="large")

    with gauche:
        st.subheader("Caractéristiques")
        st.selectbox("Partir d'une commune existante (facultatif)", codes, key="s_preset", placeholder="Saisie manuelle",
                     format_func=lambda c: "Saisie manuelle" if c is None else noms[c],
                     on_change=appliquer_preset)

        st.selectbox("Région", cfg["regions"], key="s_region")
        provinces = cfg["provinces_par_region"][st.session_state["s_region"]]
        if st.session_state["s_province"] not in provinces:
            st.session_state["s_province"] = provinces[0]
        st.selectbox("Province", provinces, key="s_province")
        st.selectbox("Type de commune", cfg["types_commune"], key="s_type",
                     format_func=libelle_type)

        a, b, c = st.columns(3)
        a.number_input("Sièges circ.", min_value=1, max_value=int(df["nSieges"].max()),
                       step=1, key="s_sieges")
        b.number_input("Sièges total", min_value=1,
                       max_value=int(df["seats_total"].max()), step=1, key="s_seats_total")
        c.number_input("Nb circ.", min_value=1, max_value=int(df["nb_circ"].max()),
                       step=1, key="s_nb_circ")
        st.slider("Participation en 2015 (%)", 0.0, 100.0, step=0.1, key="s_t2015")
        st.selectbox("Parti gagnant en 2015", PARTIS_4, key="s_lead")

    s = st.session_state
    ligne = {"nSieges": s["s_sieges"], "turnout_2015": s["s_t2015"],
             "seats_total": s["s_seats_total"], "nb_circ": s["s_nb_circ"],
             "region_name": s["s_region"], "commune_type": s["s_type"],
             "province_name": s["s_province"], "lead_2015_4": s["s_lead"]}

    with droite:
        st.subheader("Résultats")
        tab_reg, tab_clf = st.tabs(["Participation", "Parti gagnant"])

        with tab_reg:
            X = pd.DataFrame([ligne])[cfg["num_reg"] + cfg["cat_reg"]]
            pred = float(np.clip(modele_reg.predict(X)[0], 0, 1))
            moy_reg = df.loc[df["region_name"] == s["s_region"], "txParticipation"].mean()
            moy_nat = df["txParticipation"].mean()
            m1, m2, m3 = st.columns(3)
            m1.metric("Participation estimée", f"{pred * 100:.1f} %")
            m2.metric("Moyenne de la région", f"{moy_reg * 100:.1f} %",
                      f"{(pred - moy_reg) * 100:+.1f} pts", delta_color="off")
            m3.metric("Moyenne nationale", f"{moy_nat * 100:.1f} %",
                      f"{(pred - moy_nat) * 100:+.1f} pts", delta_color="off")

            fig, ax = plt.subplots(figsize=(7, 2.6))
            sns.histplot(df["txParticipation"], bins=40, color="#c9d6e8", ax=ax)
            ax.axvline(pred, color="#c0392b", lw=2.5, label="Estimation")
            ax.axvline(moy_nat, color="#555", ls="--", lw=1.5, label="Moyenne nationale")
            ax.set_xlabel("Participation (0 à 1)"); ax.set_ylabel("")
            ax.set_yticks([]); ax.legend(frameon=False)
            afficher(fig)

            sr = {d["Modèle"]: d for d in cfg["scores"].get("regression", [])}.get("Régression linéaire")
            if sr:
                st.caption(f"Fiabilité du modèle (validation croisée par commune) : "
                           f"R² = {sr['R2']}, erreur moyenne ≈ {sr['MAE'] * 100:.1f} points.")

        with tab_clf:
            Xc = pd.DataFrame([ligne])[cfg["num_clf"] + cfg["cat_clf"]]
            proba = pd.Series(modele_clf.predict_proba(Xc)[0], index=modele_clf.classes_)
            proba = proba.sort_values(ascending=False)
            st.metric("Parti le plus probable", proba.index[0], f"{proba.iloc[0] * 100:.0f} % de probabilité",
                      delta_color="off")
            fig, ax = plt.subplots(figsize=(7, 2.8))
            couleurs = ["#c0392b"] + ["#9fb3cf"] * (len(proba) - 1)
            ax.barh(proba.index[::-1], proba.values[::-1] * 100, color=couleurs[::-1])
            ax.set_xlabel("Probabilité (%)"); ax.set_xlim(0, 100)
            for i, v in enumerate(proba.values[::-1] * 100):
                ax.text(v + 1, i, f"{v:.0f} %", va="center", fontsize=9)
            afficher(fig)

            sc = {d["Modèle"]: d for d in cfg["scores"].get("classification", [])}.get("Régression logistique")
            if sc:
                st.caption(f"Prudence : le modèle est modeste (F1-macro = {sc['F1_macro']}, "
                           f"accuracy = {sc['Accuracy']}), contre une baseline à 0,12. "
                           "Il indique une tendance, pas un résultat.")


# ----------------------------------------------------------------------------
# Page 4 : Typologie (clustering)
# ----------------------------------------------------------------------------
def page_typologie():
    st.title("🧩 Typologie des communes")
    st.caption("KMeans (k = 4) sur la participation, son évolution depuis 2015, la marge entre les "
               "deux premiers partis, la fragmentation, la taille et la stabilité du gagnant.")

    com = communes[~communes["cluster_nom"].str.startswith("Non classé")]
    agg = {"communes": ("commune_code", "size"),
           "participation": ("participation_2021", "mean"),
           "evolution": ("evolution", "mean"),
           "gagnant_stable_pct": ("stable", lambda s: s.mean() * 100),
           "sieges": ("sieges", "mean")}
    if "marge" in com.columns:
        agg["marge"] = ("marge", "mean")
    resume = com.groupby("cluster_nom").agg(**agg).round(1)
    st.subheader("Profil de chaque groupe")
    st.dataframe(resume)

    a, b = st.columns(2)
    with a:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=com, x="participation_2021", y="cluster_nom", ax=ax)
        ax.set_xlabel("Participation 2021 (%)"); ax.set_ylabel("")
        ax.set_title("Participation par groupe")
        afficher(fig)
    with b:
        if "marge" in com.columns:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.scatterplot(data=com, x="participation_2021", y="marge", hue="cluster_nom",
                            palette="tab10", s=18, alpha=0.7, ax=ax)
            ax.set_xlabel("Participation 2021 (%)")
            ax.set_ylabel("Marge 1er – 2e parti (points)")
            ax.set_title("Compétitivité et mobilisation")
            ax.legend(fontsize=7, title="")
            afficher(fig)

    st.subheader("Trouver une commune")
    choix = st.selectbox("Commune", sorted(communes["commune_name"].unique()))
    sel = communes[communes["commune_name"] == choix]
    for _, r in sel.iterrows():
        st.markdown(f"**{r['commune_name']}** — {r['region_name']} ({libelle_type(r['commune_type'])})")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Groupe", r["cluster_nom"])
        k2.metric("Participation 2021", f"{r['participation_2021']:.1f} %",
                  f"{r['evolution']:+.1f} pts vs 2015" if pd.notna(r["evolution"]) else None,
                  delta_color="off")
        k3.metric("Gagnant 2021", r["gagnant_2021"], f"2015 : {r['gagnant_2015']}", delta_color="off")
        k4.metric("Circonscriptions", int(r["nb_circ"]))


# ----------------------------------------------------------------------------
# Page 5 : Tests statistiques
# ----------------------------------------------------------------------------
def verdict(p):
    return "✅ différence significative (p < 0,05)" if p < 0.05 else "❌ pas de différence significative"


def page_tests():
    st.title("🧪 Tests statistiques")
    st.caption("Les tests portent sur les communes (1 ligne par commune) : les circonscriptions "
               "d'une même commune se ressemblent, les compter comme indépendantes donnerait des "
               "p-values trop petites.")

    c = communes
    t1, t2, t3, t4, t5 = st.tabs(["Intervalle de confiance", "Régions", "Rural / urbain",
                                  "Parti × région", "2015 → 2021"])
    with t1:
        t = c["participation_2021"].dropna()
        ic = stats.t.interval(0.95, len(t) - 1, loc=t.mean(), scale=stats.sem(t))
        k1, k2 = st.columns(2)
        k1.metric("Participation moyenne", f"{t.mean():.1f} %")
        k2.metric("Intervalle de confiance à 95 %", f"[{ic[0]:.1f} ; {ic[1]:.1f}]")
    with t2:
        st.markdown("**Kruskal-Wallis** : les régions ont-elles la même participation ?")
        groupes = [g["participation_2021"].dropna() for _, g in c.groupby("region_name")]
        h, p = stats.kruskal(*groupes)
        st.write(f"H = {h:.1f}, p-value = {p:.1e}")
        st.success(verdict(p)) if p < 0.05 else st.warning(verdict(p))
    with t3:
        st.markdown("**Mann-Whitney** : participation rurale contre urbaine")
        rural = c.loc[c["commune_type"] == "R", "participation_2021"].dropna()
        urbain = c.loc[c["commune_type"].isin(["M", "H"]), "participation_2021"].dropna()
        u, p = stats.mannwhitneyu(rural, urbain)
        k1, k2, k3 = st.columns(3)
        k1.metric("Rural", f"{rural.mean():.1f} %")
        k2.metric("Urbain", f"{urbain.mean():.1f} %")
        k3.metric("p-value", f"{p:.1e}")
        st.success(verdict(p)) if p < 0.05 else st.warning(verdict(p))
    with t4:
        st.markdown("**Khi-deux** : le parti gagnant dépend-il de la région ?")
        parti = np.where(c["gagnant_2021"].isin(["RNI", "PAM", "PI"]), c["gagnant_2021"], "Autres")
        tableau = pd.crosstab(c["region_name"], parti)
        chi2, p, ddl, _ = stats.chi2_contingency(tableau)
        v = np.sqrt(chi2 / (tableau.values.sum() * (min(tableau.shape) - 1)))
        k1, k2, k3 = st.columns(3)
        k1.metric("Khi-deux", f"{chi2:.0f}")
        k2.metric("p-value", f"{p:.1e}")
        k3.metric("V de Cramér", f"{v:.2f}")
        st.caption("V proche de 0 : lien faible ; proche de 1 : lien fort.")
        st.dataframe(tableau)
    with t5:
        suivi = c.dropna(subset=["participation_2015", "participation_2021"])
        w = stats.wilcoxon(suivi["participation_2015"], suivi["participation_2021"])
        stable = (suivi["gagnant_2015"] == suivi["gagnant_2021"]).mean() * 100
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Participation 2015", f"{suivi['participation_2015'].mean():.1f} %")
        k2.metric("Participation 2021", f"{suivi['participation_2021'].mean():.1f} %")
        k3.metric("p-value (Wilcoxon)", f"{w.pvalue:.1e}")
        k4.metric("Même gagnant 2015 et 2021", f"{stable:.1f} %")
        st.caption("L'écart est significatif mais faible en pratique ; le vote, lui, est volatil.")


# ----------------------------------------------------------------------------
# Page 6 : Mobilisation (prescriptive)
# ----------------------------------------------------------------------------
def page_mobilisation():
    st.title("🎯 Où mobiliser en priorité ?")
    st.caption("La participation réelle est comparée à celle attendue par un modèle de la structure "
               "(région, type de commune, taille), avec des prédictions hors échantillon.")

    seuil = st.slider("Seuil de participation visé", 0.30, 0.70, 0.50, 0.01, format="%.2f")
    bas = df[df["txParticipation"] < seuil]
    k1, k2, k3 = st.columns(3)
    k1.metric("Circonscriptions sous le seuil", f"{len(bas):,}".replace(",", " "),
              f"{len(bas) / len(df) * 100:.1f} % du total", delta_color="off")
    k2.metric("Participation moyenne de ce groupe",
              f"{bas['txParticipation'].mean() * 100:.1f} %" if len(bas) else "–")
    k3.metric("Gain moyen pour atteindre le seuil",
              f"+{(seuil - bas['txParticipation'].mean()) * 100:.1f} pts" if len(bas) else "–")

    st.subheader("Régions")
    reg = df.groupby("region_name").agg(
        participation=("txParticipation", "mean"),
        circonscriptions=("txParticipation", "size"),
        sous_seuil=("txParticipation", lambda s: (s < seuil).sum()))
    reg["pct_sous_seuil"] = (reg["sous_seuil"] / reg["circonscriptions"] * 100).round(1)
    reg["participation"] = (reg["participation"] * 100).round(1)
    prio = charger_csv("priorite_regions.csv")
    if prio is not None and "ecart_moyen" in prio.columns:
        reg = reg.join(prio.set_index("region_name")["ecart_moyen"])
        reg = reg.rename(columns={"ecart_moyen": "écart vs attendu"})
    reg = reg.sort_values("pct_sous_seuil", ascending=False)

    a, b = st.columns([1.2, 1])
    with a:
        st.dataframe(reg)
    with b:
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        r = reg["pct_sous_seuil"].sort_values()
        ax.barh(r.index, r.values, color="#c0392b")
        ax.set_xlabel(f"% de circonscriptions sous {seuil:.0%}"); ax.set_ylabel("")
        afficher(fig)
    top_reg = reg.index[0]
    st.success(f"Région prioritaire pour ce seuil : **{top_reg}** "
               f"({reg.iloc[0]['pct_sous_seuil']:.0f} % de ses circonscriptions sous {seuil:.0%}).")

    st.subheader("Communes les plus en retrait par rapport à l'attendu")
    ret = charger_csv("communes_en_retrait.csv")
    if ret is None:
        st.info("Fichier communes_en_retrait.csv absent.")
    else:
        n = st.slider("Nombre de communes affichées", 5, min(50, len(ret)), 10)
        st.dataframe(ret.head(n), hide_index=True)
        st.download_button("Télécharger la liste (CSV)", ret.to_csv(index=False).encode("utf-8-sig"),
                           "communes_en_retrait.csv", "text/csv")
        st.caption("Écart négatif = participation inférieure à celle attendue. "
                   "Ce sont des pistes à vérifier sur le terrain, pas des conclusions.")


# ----------------------------------------------------------------------------
# Page 7 : Méthode
# ----------------------------------------------------------------------------
def page_methode():
    st.title("📚 Méthode, modèles et limites")

    st.subheader("Démarche")
    st.markdown(
        "1. **Fusion** de deux fichiers (circonscriptions 2021 × communes) sur `idCommune`, "
        "enrichie des résultats de 2015.\n"
        "2. **Prétraitement** : colonnes vides ou en double retirées, participations > 1 écartées, "
        "valeurs manquantes traitées.\n"
        "3. **Analyses** : descriptive, exploratoire, prédictive, inférentielle, prescriptive.\n"
        "4. **Validation honnête** : validation croisée par commune (`GroupKFold`), et seulement des "
        "variables connues avant le scrutin."
    )

    st.subheader("Scores des modèles")
    sc = cfg.get("scores", {})
    a, b = st.columns(2)
    with a:
        st.markdown("**Régression** (participation)")
        if sc.get("regression"):
            st.dataframe(pd.DataFrame(sc["regression"]), hide_index=True)
        st.caption("R² : part de variance expliquée. MAE : erreur moyenne en points de participation (0 à 1).")
    with b:
        st.markdown("**Classification** (parti gagnant)")
        if sc.get("classification"):
            st.dataframe(pd.DataFrame(sc["classification"]), hide_index=True)
        st.caption("Le F1-macro tient compte de toutes les classes ; c'est le score à regarder.")
    if sc.get("clustering"):
        st.markdown(f"**Clustering** : k = {sc['clustering']['k']}, "
                    f"silhouette = {sc['clustering']['silhouette']}")

    st.subheader("Variables utilisées")
    st.markdown(f"- Régression : `{'`, `'.join(cfg['num_reg'] + cfg['cat_reg'])}`\n"
                f"- Classification : `{'`, `'.join(cfg['num_clf'] + cfg['cat_clf'])}`")

    st.subheader("Limites")
    st.markdown(
        "- Seulement deux élections et pas de nombre d'inscrits.\n"
        "- Corrélation n'est pas causalité.\n"
        "- Les modèles décrivent des liens structurels : ils ne prévoient pas les résultats "
        "d'une prochaine élection.\n"
        "- La silhouette du clustering est modeste : la typologie est descriptive."
    )


# ----------------------------------------------------------------------------
# Navigation
# ----------------------------------------------------------------------------
PAGES = {
    "🏠 Accueil": page_accueil,
    "📊 Exploration": page_exploration,
    "🔮 Simulateur": page_simulateur,
    "🧩 Typologie": page_typologie,
    "🧪 Tests statistiques": page_tests,
    "🎯 Mobilisation": page_mobilisation,
    "📚 Méthode": page_methode,
}

st.sidebar.title("Élections communales 2021")
choix_page = st.sidebar.radio("Navigation", list(PAGES), label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Mini-projet d'analyse de données · Maroc")
PAGES[choix_page]()