"""Construction des variables : reprise à l'identique du notebook Projet.ipynb."""
import numpy as np
import pandas as pd

WINDOW_SECONDS = 24 * 3600
MAX_GAP_HOURS = 720

CATEGORIES = ["entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
              "health_fitness", "home", "kids_pets", "misc_net", "misc_pos",
              "personal_care", "shopping_net", "shopping_pos", "travel"]

RAW_COLUMNS = ["trans_date_trans_time", "dob", "cc_num", "category", "amt", "gender",
               "city_pop", "lat", "long", "merch_lat", "merch_long"]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def _card_history(df):
    n = len(df)
    t = df["unix_time"].to_numpy(dtype=float)
    amt = df["amt"].to_numpy(dtype=float)
    mlat = df["merch_lat"].to_numpy(dtype=float)
    mlon = df["merch_long"].to_numpy(dtype=float)

    n_prev, cnt24, sum24 = np.zeros(n), np.zeros(n), np.zeros(n)
    avg_prev, gap_h, dist_prev = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)

    for idx in df.groupby("cc_num").indices.values():
        tt, aa = t[idx], amt[idx]
        pos = np.arange(len(idx))
        cs = np.concatenate([[0.0], np.cumsum(aa)])
        start = np.searchsorted(tt, tt - WINDOW_SECONDS, side="left")
        n_prev[idx] = pos
        cnt24[idx] = pos - start
        sum24[idx] = cs[pos] - cs[start]
        with np.errstate(invalid="ignore", divide="ignore"):
            avg_prev[idx] = np.where(pos > 0, cs[pos] / np.maximum(pos, 1), np.nan)
        if len(idx) > 1:
            gap_h[idx[1:]] = np.diff(tt) / 3600
            dist_prev[idx[1:]] = haversine_km(mlat[idx[:-1]], mlon[idx[:-1]], mlat[idx[1:]], mlon[idx[1:]])

    out = pd.DataFrame({"n_prev_txn": n_prev, "txn_count_24h": cnt24, "amt_sum_24h": sum24,
                        "amt_to_avg_ratio": amt / avg_prev, "time_since_prev_h": gap_h,
                        "dist_from_prev_merch_km": dist_prev}, index=df.index)
    out["amt_to_avg_ratio"] = out["amt_to_avg_ratio"].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    out["time_since_prev_h"] = out["time_since_prev_h"].fillna(MAX_GAP_HOURS).clip(upper=MAX_GAP_HOURS)
    out["dist_from_prev_merch_km"] = out["dist_from_prev_merch_km"].fillna(0.0)
    return out


class DataError(ValueError):
    """Erreur de données brutes : `problems` liste (champ, message) pour chaque champ fautif."""

    def __init__(self, problems):
        self.problems = problems
        super().__init__("; ".join(f"{c} : {m}" for c, m in problems))


NUMERIC_RULES = {  # colonne -> (min, max, description)
    "amt": (0.0, None, "doit être un nombre supérieur à 0"),
    "city_pop": (0, None, "doit être un nombre positif ou nul"),
    "lat": (-90, 90, "doit être une latitude entre -90 et 90"),
    "long": (-180, 180, "doit être une longitude entre -180 et 180"),
    "merch_lat": (-90, 90, "doit être une latitude entre -90 et 90"),
    "merch_long": (-180, 180, "doit être une longitude entre -180 et 180"),
}


def check_raw(df):
    """Vérifie les colonnes brutes et renvoie la liste (champ, message) des problèmes."""
    problems = []
    for c in RAW_COLUMNS:
        if c not in df.columns:
            problems.append((c, "colonne absente"))
    if problems:
        return problems

    for c, (lo, hi, desc) in NUMERIC_RULES.items():
        num = pd.to_numeric(df[c], errors="coerce")
        bad_type = num.isna()
        if bad_type.any():
            ex = df.loc[bad_type, c].iloc[0]
            problems.append((c, f"valeur non numérique ou vide (ex. {ex!r}, ligne {int(bad_type.idxmax())})"))
            continue
        if (lo is not None and (num < lo).any()) or (hi is not None and (num > hi).any()) \
                or (c == "amt" and (num <= 0).any()):
            problems.append((c, desc))

    dates = {}
    for c in ["trans_date_trans_time", "dob"]:
        d = pd.to_datetime(df[c], errors="coerce")
        if d.isna().any():
            ex = df.loc[d.isna(), c].iloc[0]
            problems.append((c, f"date invalide ou vide (ex. {ex!r}, ligne {int(d.isna().idxmax())})"))
        dates[c] = d
    if len(dates) == 2 and not any(p[0] in dates for p in problems):
        if (dates["dob"] >= dates["trans_date_trans_time"]).any():
            problems.append(("dob", "la date de naissance doit être antérieure à la transaction"))

    cc = df["cc_num"].astype(str).str.strip()
    if (cc.isin(["", "nan", "None"])).any():
        problems.append(("cc_num", "identifiant de carte vide"))
    cat = df["category"]
    unknown = sorted(set(cat.dropna().astype(str)) - set(CATEGORIES))
    if cat.isna().any() or unknown:
        problems.append(("category", f"catégorie inconnue ({', '.join(unknown) or 'vide'}) ; "
                                      f"valeurs acceptées : {', '.join(CATEGORIES)}"))
    if not df["gender"].astype(str).str.upper().isin(["M", "F"]).all():
        problems.append(("gender", "doit valoir M ou F"))
    return problems


def build_features(df):
    """Transactions brutes (format du dataset) -> variables du modèle.
    Lève DataError en nommant les champs fautifs si les données brutes sont invalides."""
    problems = check_raw(df)
    if problems:
        raise DataError(problems)
    df = df.copy()
    for c in NUMERIC_RULES:
        df[c] = pd.to_numeric(df[c])
    df["gender"] = df["gender"].astype(str).str.upper()
    df["cc_num"] = df["cc_num"].astype(str).str.strip()
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])
    df = df.sort_values("trans_date_trans_time", kind="stable").reset_index(drop=True)
    ts = df["trans_date_trans_time"]

    df["hour"] = ts.dt.hour
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)
    df["unix_time"] = ts.astype("int64") // 10**9 if "unix_time" not in df.columns else df["unix_time"]
    df["age"] = (ts - df["dob"]).dt.days / 365.25
    df["log_amt"] = np.log1p(df["amt"])
    df["distance_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])

    df = pd.concat([df, _card_history(df)], axis=1)
    df["has_history"] = (df["n_prev_txn"] > 0).astype(int)
    df["is_online"] = df["category"].str.endswith("_net").astype(int)
    return df
