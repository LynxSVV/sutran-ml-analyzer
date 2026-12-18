
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def read_csv_flexible(file_or_path):
    return pd.read_csv(file_or_path, sep=";", encoding="latin1", low_memory=False)


def load_default_data():
    p1, p2 = DATA/"sutran_2019_2021.csv", DATA/"sutran_2022.csv"
    d1 = read_csv_flexible(p1) if p1.exists() else None
    d2 = read_csv_flexible(p2) if p2.exists() else None
    return d1, d2


def clean_1921(df):
    d = df.copy()
    for c in ["LATITUD", "LONGITUD", "LIMITE_VELOCIDAD", "VELOCIDAD_DETECTADA"]:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")

    # El diccionario oficial indica FECHA_PAPELETA en formato aaaammdd.
    d["FECHA_PAPELETA"] = pd.to_datetime(
        d["FECHA_PAPELETA"].astype("Int64").astype(str),
        format="%Y%m%d", errors="coerce"
    )
    d["FECHA_CORTE"] = pd.to_datetime(
        d["FECHA_CORTE"].astype("Int64").astype(str),
        format="%Y%m%d", errors="coerce"
    )

    d = d.dropna(subset=[
        "LATITUD", "LONGITUD", "VELOCIDAD_DETECTADA",
        "LIMITE_VELOCIDAD", "FECHA_PAPELETA"
    ])
    # Rango geográfico amplio del territorio peruano continental.
    d = d[
        d["LATITUD"].between(-18.5, 0)
        & d["LONGITUD"].between(-82, -68)
    ].copy()

    d["EXCESO_KMH"] = d["VELOCIDAD_DETECTADA"] - d["LIMITE_VELOCIDAD"]
    d["MES"] = d["FECHA_PAPELETA"].dt.month
    d["DIA_SEMANA"] = d["FECHA_PAPELETA"].dt.dayofweek
    # No se crea HORA: la fuente solo proporciona fecha, no hora.
    return d


def clean_2022(df):
    d = df.copy()
    d.columns = [c.strip().upper().replace(" ", "_") for c in d.columns]

    for c in ["VELOCIDAD_FISCALIZADA", "VELOCIDAD_DETECTADA"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    d["FECHA_PAPELETA"] = pd.to_datetime(
        d["FECHA_PAPELETA"], dayfirst=True, errors="coerce"
    )
    d = d.dropna(subset=[
        "VELOCIDAD_FISCALIZADA", "VELOCIDAD_DETECTADA",
        "FECHA_PAPELETA"
    ]).copy()

    d["EXCESO_KMH"] = d["VELOCIDAD_DETECTADA"] - d["VELOCIDAD_FISCALIZADA"]
    d["DIA_SEMANA"] = d["FECHA_PAPELETA"].dt.dayofweek
    d["MES"] = d["FECHA_PAPELETA"].dt.month
    # No existe una columna de hora en el diccionario ni en el CSV.
    return d
