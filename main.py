"""Import des séries CGM ShanghaiT1DM et ShanghaiT2DM.  Dépendances : pandas, python-calamine"""

from pathlib import Path
import pandas as pd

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

df = lire_shanghai()
print(df.groupby("source").agg(patients=("patient", "nunique"),
                               fichiers=("fichier", "nunique"),
                               mesures_cgm=("cgm", "count")))
