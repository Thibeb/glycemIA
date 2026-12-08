##### IMPORT
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


DATASETS = Path(__file__).parent / "datasets"
SOURCES = {"T1DM": DATASETS / "Shanghai_T1DM", "T2DM": DATASETS / "Shanghai_T2DM"}

# Début du nom de colonne (minuscules, sans espaces) -> nom commun aux deux sources
COLONNES = {
    "date": "date",
    "cgm": "cgm",                                   # mg/dL
    "cbg": "cbg",                                   # mg/dL
    "bloodketone": "blood_ketone",                  # mmol/L
    "dietaryintake": "dietary_intake",
    "进食量": "dietary_intake",
    "insulindose-s.c.": "insulin_sc",
    "insulindose-i.v.": "insulin_iv",
    "non-insulinhypoglycemicagents": "non_insulin_agents",
    "csii-bolusinsulin": "csii_bolus",
    "csii-basalinsulin": "csii_basal",
    "胰岛素泵基础量": "csii_basal",
    "饮食": "diet_text",                            # description des repas (texte)
}


def nom_commun(col):
    """'CGM (mg / dl)' ou 'CGM ' -> 'cgm'"""
    n = "".join(str(col).split()).lower()
    return next((v for debut, v in COLONNES.items() if n.startswith(debut)), col)


def lire_fichier(path, source):
    df = pd.read_excel(path, engine="calamine").rename(columns=nom_commun)
    df = fusionner_doublons(df)
    df["date"] = pd.to_datetime(df["date"])
    df["cgm"] = pd.to_numeric(df["cgm"], errors="coerce")
    df["source"] = source
    df["patient"] = path.stem.split("_")[0]   # "1002_0_20210504" -> "1002"
    df["fichier"] = path.stem
    return df


def lire_shanghai():
    dfs = [
        lire_fichier(f, source)
        for source, dossier in SOURCES.items()
        for f in sorted(dossier.glob("*.xls*"))
        if not f.name.startswith("~$")
    ]
    return pd.concat(dfs, ignore_index=True)

def fusionner_doublons(df):
    """Fusionne les colonnes de même nom : garde la première valeur non vide de chaque ligne."""
    return pd.DataFrame({
        nom: df.loc[:, df.columns == nom].bfill(axis=1).iloc[:, 0]
        for nom in dict.fromkeys(df.columns)
    })

CACHE = DATASETS / "shanghai.pkl"

def charger_donnees(force=False):
    """Lit les .xls une seule fois, puis réutilise le cache shanghai.pkl."""
    if CACHE.exists() and not force:
        return pd.read_pickle(CACHE)
    df = lire_shanghai()
    df.to_pickle(CACHE)
    return df

df = charger_donnees()

print(df.groupby("source").agg(patients=("patient", "nunique"),
                               fichiers=("fichier", "nunique"),
                               mesures_cgm=("cgm", "count")))



##############
##### DECOUPAGE CHRONOLOGIQUE

def plot_patient(df, patient):
    """Glycémie CGM d'un patient au cours du temps, un graphique par enregistrement."""
    d = df[df["patient"] == str(patient)]
    if d.empty:
        raise ValueError(f"Patient {patient} introuvable. Patients : {sorted(df['patient'].unique())}")

    fichiers = sorted(d["fichier"].unique())
    fig, axes = plt.subplots(len(fichiers), 1, figsize=(12, 3.5 * len(fichiers)),
                             sharey=True, squeeze=False)

    for ax, fichier in zip(axes[:, 0], fichiers):
        g = d[d["fichier"] == fichier].sort_values("date")

        ax.axhspan(70, 180, color="0.92", zorder=0)                  # zone cible
        ax.text(0.005, 180, " cible 70–180 mg/dL", transform=ax.get_yaxis_transform(),
                va="bottom", fontsize=8, color="0.4")
        ax.plot(g["date"], g["cgm"], lw=1.5, color="#2a6fdb")

        ax.set_title(f"Patient {patient} ({g['source'].iloc[0]}) — {fichier}", loc="left")
        ax.set_ylabel("Glycémie (mg/dL)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%Hh"))
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    plt.show()


plot_patient(df, "1001")

# Découpage chronologique --------------------------------------------
def split_chrono(df: pd.DataFrame, train_ratio: float, val_ratio: float):
    """Découpe chaque enregistrement en train / validation / test SANS mélanger.

    Chaque enregistrement (colonne 'fichier') est une série indépendante :
    on le coupe dans l'ordre du temps (début -> train, milieu -> val, fin -> test),
    puis on regroupe les morceaux de tous les enregistrements.

    Retourne (train, val, test).
    """
    trains, vals, tests = [], [], []
    for fichier, g in df.groupby("fichier"):
        g = g.sort_values("date")
        n = len(g)
        i_val = int(n * train_ratio)                  # début de la validation
        i_test = int(n * (train_ratio + val_ratio))   # début du test
        trains.append(g.iloc[:i_val])
        vals.append(g.iloc[i_val:i_test])
        tests.append(g.iloc[i_test:])

    train, val, test = pd.concat(trains), pd.concat(vals), pd.concat(tests)
    for nom, part in [("Train", train), ("Val", val), ("Test", test)]:
        print(f"{nom:5} : {len(part)} mesures ({len(part) / len(df):.0%}), "
              f"soit ≈ {len(part) / 96:.0f} jours cumulés")   # 96 mesures de 15 min par jour
    return train, val, test


train, val, test = split_chrono(df, 0.7, 0.15)

######## modèle naif
######## modèle naïf

def modele_naif(df, h):
    """Persistance : prévision à h pas (de 15 min) = dernière valeur connue.
    Le décalage est fait dans chaque enregistrement, pour ne pas mélanger deux patients."""
    df = df.sort_values(["fichier", "date"])
    return df.groupby("fichier")["cgm"].shift(h)


def evaluer(y_vrai, y_pred):
    """MAE et RMSE en mg/dL, sur les points où vraie valeur et prévision existent."""
    ok = y_vrai.notna() & y_pred.notna()
    erreur = y_vrai[ok] - y_pred[ok]
    return erreur.abs().mean(), (erreur ** 2).mean() ** 0.5


for h in [1, 2, 4]:                                  # 15, 30 et 60 minutes
    pred = modele_naif(df, h)
    mae, rmse = evaluer(test["cgm"], pred.loc[test.index])
    print(f"Horizon {h * 15:>2} min : MAE = {mae:5.1f} mg/dL   RMSE = {rmse:5.1f} mg/dL")

### 