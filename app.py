"""Démo : détection de transactions frauduleuses (Sujet 4 – Projet IDS4 ML).

L'utilisateur saisit les variables ORIGINALES du dataset ; le feature engineering
(features.py, identique au notebook) est appliqué automatiquement avant la prédiction.
"""
import datetime as dt
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import CATEGORIES, RAW_COLUMNS, DataError, build_features

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Détecteur de fraude", page_icon="🛡️", layout="centered")

EXAMPLES = {
    "Achat courant": dict(date=dt.date(2020, 6, 21), time=dt.time(14, 30), cc="4000000000000001",
                          cat="grocery_pos", amt=35.0, gender="F", city_pop=50000, dob=dt.date(1978, 3, 12),
                          lat=40.70, lon=-74.00, mlat=40.75, mlon=-74.05),
    "Achat nocturne en ligne": dict(date=dt.date(2020, 6, 21), time=dt.time(23, 40), cc="4000000000000002",
                                    cat="misc_net", amt=1100.0, gender="M", city_pop=300, dob=dt.date(1985, 7, 1),
                                    lat=40.70, lon=-74.00, mlat=41.20, mlon=-73.40),
    "Cas limite": dict(date=dt.date(2020, 6, 21), time=dt.time(2, 15), cc="4000000000000003",
                       cat="shopping_net", amt=850.0, gender="M", city_pop=800, dob=dt.date(1970, 1, 1),
                       lat=40.70, lon=-74.00, mlat=41.50, mlon=-73.00),
}
DEFAULT = EXAMPLES["Achat courant"]


@st.cache_resource
def load_artifact():
    return joblib.load("demo_model/fraud_detector.joblib")


art = load_artifact()
model, THRESHOLD, FEATURES = art["pipeline"], art["threshold"], art["features"]


def score(feats: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(feats[FEATURES])[:, 1]


if "history" not in st.session_state:
    st.session_state.history = pd.DataFrame(columns=RAW_COLUMNS)

st.title("🛡️ Détecteur de transactions frauduleuses")
st.caption(f"Projet IDS4 – Machine Learning · Modèle : {art['model_name']} ({art['strategy']}) · "
           f"seuil de décision (validation temporelle) : {THRESHOLD:.4f}")

tab1, tab2 = st.tabs(["Une transaction", "Fichier CSV"])

# ---------------------------------------------------------------- Une transaction
with tab1:
    st.write("Saisis les **variables originales** de la transaction. Les variables calculées "
             "(heure, distance, historique de la carte, etc.) sont déduites automatiquement.")
    ex = st.selectbox("Charger un exemple", ["—"] + list(EXAMPLES))
    d = EXAMPLES.get(ex, DEFAULT)
    k = ex  # change les clés des widgets quand l'exemple change

    st.subheader("Transaction")
    c1, c2 = st.columns(2)
    date = c1.date_input("trans_date_trans_time : date", d["date"], min_value=dt.date(2000, 1, 1),
                         max_value=dt.date(2035, 12, 31), key=f"date{k}")
    time = c2.time_input("trans_date_trans_time : heure", d["time"], key=f"time{k}", step=60)
    cc = c1.text_input("cc_num : numéro de carte (identifiant)", d["cc"], key=f"cc{k}",
                       help="Sert à regrouper les transactions d'une même carte (historique).")
    cat = c2.selectbox("category", CATEGORIES, index=CATEGORIES.index(d["cat"]), key=f"cat{k}")
    amt = c1.number_input("amt : montant ($)", 0.5, 30000.0, float(d["amt"]), step=5.0, key=f"amt{k}")

    st.subheader("Titulaire")
    c3, c4 = st.columns(2)
    gender = c3.selectbox("gender", ["F", "M"], index=["F", "M"].index(d["gender"]), key=f"g{k}")
    dob = c4.date_input("dob : date de naissance", d["dob"], min_value=dt.date(1920, 1, 1),
                        max_value=dt.date(2005, 12, 31), key=f"dob{k}")
    city_pop = c3.number_input("city_pop : population de la ville", 0, 10_000_000, int(d["city_pop"]), step=100, key=f"pop{k}")
    lat = c3.number_input("lat : latitude du titulaire", -90.0, 90.0, float(d["lat"]), format="%.4f", key=f"lat{k}")
    lon = c4.number_input("long : longitude du titulaire", -180.0, 180.0, float(d["lon"]), format="%.4f", key=f"lon{k}")

    st.subheader("Marchand")
    c5, c6 = st.columns(2)
    mlat = c5.number_input("merch_lat : latitude du marchand", -90.0, 90.0, float(d["mlat"]), format="%.4f", key=f"mlat{k}")
    mlon = c6.number_input("merch_long : longitude du marchand", -180.0, 180.0, float(d["mlon"]), format="%.4f", key=f"mlon{k}")

    keep = st.checkbox("Ajouter cette transaction à l'historique de la carte", value=True,
                       help="Les transactions suivantes de la même carte bénéficieront de cet historique "
                            "(nombre de transactions sur 24 h, montant moyen, délai depuis la précédente...).")

    if st.button("Analyser la transaction", type="primary", width="stretch"):
        new = pd.DataFrame([{
            "trans_date_trans_time": dt.datetime.combine(date, time), "dob": pd.Timestamp(dob), "cc_num": cc,
            "category": cat, "amt": amt, "gender": gender, "city_pop": city_pop,
            "lat": lat, "long": lon, "merch_lat": mlat, "merch_long": mlon,
        }])
        past = st.session_state.history
        allrows = pd.concat([past, new], ignore_index=True) if len(past) else new.copy()
        allrows["_new"] = [False] * len(past) + [True]
        try:
            feats = build_features(allrows)
            row = feats[feats["_new"]].tail(1)
            p = float(score(row)[0])
        except DataError as e:
            st.error("Certains champs sont invalides :")
            for champ, msg in e.problems:
                st.markdown(f"- **`{champ}`** : {msg}")
            st.stop()
        except Exception as e:  # erreur inattendue : on l'explique au lieu d'afficher la trace
            st.error(f"Erreur inattendue pendant la prédiction ({type(e).__name__}) : {e}")
            st.stop()

        if p >= THRESHOLD:
            st.error(f"### Transaction suspecte\nScore de fraude : **{p:.1%}** (seuil d'alerte : {THRESHOLD:.1%})")
        else:
            st.success(f"### Transaction légitime\nScore de fraude : **{p:.1%}** (seuil d'alerte : {THRESHOLD:.1%})")
        st.progress(min(p, 1.0), text=f"Score {p:.1%}  ·  seuil {THRESHOLD:.1%}")

        n_prev = int(row["n_prev_txn"].iloc[0])
        st.caption(f"Historique de la carte utilisé : {n_prev} transaction(s) antérieure(s)." if n_prev
                   else "Aucune transaction antérieure pour cette carte : variables d'historique à leurs valeurs par défaut.")
        with st.expander("Variables calculées (feature engineering) envoyées au modèle"):
            st.dataframe(row[FEATURES].T.astype(str).rename(columns={row.index[0]: "valeur"}))

        if keep:
            st.session_state.history = pd.concat([past, new], ignore_index=True)

    h = st.session_state.history
    if len(h):
        with st.expander(f"Historique de la session ({len(h)} transaction(s))"):
            st.dataframe(h, width="stretch")
            if st.button("Vider l'historique"):
                st.session_state.history = pd.DataFrame(columns=RAW_COLUMNS)
                st.rerun()

# ---------------------------------------------------------------- Fichier CSV
with tab2:
    st.write("Chargez des transactions **brutes** (colonnes originales du dataset, dont "
             f"`{', '.join(RAW_COLUMNS)}`). Le feature engineering est appliqué automatiquement.")
    up = st.file_uploader("Fichier CSV", type="csv")
    if up is not None:
        raw = pd.read_csv(up)
        try:
            feats = build_features(raw)
        except DataError as e:
            st.error("Le fichier contient des champs invalides :")
            for champ, msg in e.problems:
                st.markdown(f"- **`{champ}`** : {msg}")
            feats = None
        except Exception as e:
            st.error(f"Erreur inattendue ({type(e).__name__}) : {e}")
            feats = None
        if feats is not None:
            feats["score_fraude"] = score(feats)
            feats["alerte"] = (feats["score_fraude"] >= THRESHOLD).astype(int)
            n, nk = len(feats), int(feats["alerte"].sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Transactions", f"{n:,}")
            m2.metric("Alertes", f"{nk:,}")
            m3.metric("Taux d'alerte", f"{nk / n:.2%}")
            if "is_fraud" in feats.columns:
                from sklearn.metrics import f1_score, precision_score, recall_score
                y = feats["is_fraud"]
                st.write(f"Vérité terrain présente : précision {precision_score(y, feats['alerte']):.3f} · "
                         f"rappel {recall_score(y, feats['alerte']):.3f} · F1 {f1_score(y, feats['alerte']):.3f}")
            cols = ["trans_date_trans_time", "category", "amt", "score_fraude", "alerte"]
            st.dataframe(feats.sort_values("score_fraude", ascending=False)[cols].head(200), width="stretch")
            st.download_button("Télécharger les résultats (CSV)", feats[cols].to_csv(index=False).encode(),
                               "resultats_fraude.csv", "text/csv")

st.divider()
st.caption("Démo pédagogique : le modèle est entraîné sur un jeu de données de transactions simulées et "
           "ne doit pas être utilisé en production.")
