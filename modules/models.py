
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, adjusted_rand_score,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


EARTH_RADIUS_KM = 6371.0088


def haversine_matrix(lat_lon_deg):
    """Matriz angular Haversine (radianes) entre pares de coordenadas."""
    x = np.radians(np.asarray(lat_lon_deg, dtype=float))
    lat, lon = x[:, 0], x[:, 1]
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    )
    return 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def latlon_to_unit_sphere(lat_lon_deg):
    """
    Convierte latitud/longitud a XYZ sobre una esfera unitaria.
    La distancia euclidiana de cuerda en XYZ es monotónica con la
    distancia angular de círculo máximo, por lo que es adecuada para
    aproximar agrupamiento geográfico con K-Means.
    """
    coords = np.radians(np.asarray(lat_lon_deg, dtype=float))
    lat, lon = coords[:, 0], coords[:, 1]
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    return np.column_stack([x, y, z])


def run_kmeans(df, k=5, sample_size=10000, random_state=42):
    s = df.sample(min(sample_size, len(df)), random_state=random_state).copy()
    coords = s[["LATITUD", "LONGITUD"]].to_numpy()

    # Referencia incorrecta para geografía: K-Means sobre grados lat/lon.
    naive_model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    naive_labels = naive_model.fit_predict(coords)

    # Alternativa geográfica: K-Means en XYZ de esfera unitaria.
    spherical = latlon_to_unit_sphere(coords)
    model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = model.fit_predict(spherical)
    s["CLUSTER"] = labels

    # Silhouette con distancia Haversine; se limita la matriz a 2,000 puntos.
    eval_n = min(2000, len(s))
    eval_idx = np.random.default_rng(random_state).choice(len(s), eval_n, replace=False)
    eval_dist = haversine_matrix(coords[eval_idx])
    eval_labels = labels[eval_idx]
    sil_hav = (
        silhouette_score(eval_dist, eval_labels, metric="precomputed")
        if len(np.unique(eval_labels)) > 1 and len(np.unique(eval_labels)) < eval_n
        else np.nan
    )

    return s, {
        "Inercia_esfera_unidad": float(model.inertia_),
        "Silhouette_Haversine": float(sil_hav),
        "Davies_Bouldin_esfera": float(davies_bouldin_score(spherical, labels)),
        "ARI_euclidiana_vs_esferica": float(adjusted_rand_score(naive_labels, labels)),
        "Muestra": len(s),
        "Metodo": "K-Means sobre coordenadas XYZ de esfera unitaria"
    }


def run_agnes(df, k=5, sample_size=1200, random_state=42):
    # El costo de memoria de la matriz de distancias es O(n^2).
    s = df.sample(min(sample_size, len(df)), random_state=random_state).copy()
    coords = s[["LATITUD", "LONGITUD"]].to_numpy()
    dist = haversine_matrix(coords)
    model = AgglomerativeClustering(
        n_clusters=k, metric="precomputed", linkage="average"
    )
    labels = model.fit_predict(dist)
    s["CLUSTER"] = labels
    sil = (
        silhouette_score(dist, labels, metric="precomputed")
        if len(np.unique(labels)) > 1 else np.nan
    )
    return s, {
        "Silhouette_Haversine": float(sil),
        "Muestra_evaluada": len(s),
        "Distancia": "Haversine",
        "Enlace": "Average"
    }


def run_knn(df, k=5):
    d = df.copy()
    d = d[d["EXCESO_KMH"] > 0].copy()

    # Variable objetivo operacional derivada del exceso de velocidad.
    d["CLASE_EXCESO"] = pd.cut(
        d["EXCESO_KMH"],
        bins=[0, 10, 20, np.inf],
        labels=["Leve", "Moderado", "Alto"],
        include_lowest=True
    )
    d = d.dropna(subset=["CLASE_EXCESO"])

    candidates = [
        "DEPARTAMENTO", "CARRETERA", "TIPO_DE_VEHÍCULO",
        "TIPO_DE_VEHICULO", "MES", "DIA_SEMANA", "VELOCIDAD_FISCALIZADA"
    ]
    features = [c for c in candidates if c in d.columns]
    if len(features) < 2 or d["CLASE_EXCESO"].nunique() < 2:
        raise ValueError("No hay suficientes variables o clases para entrenar KNN.")

    X, y = d[features].copy(), d["CLASE_EXCESO"].astype(str)

    # Identificar explícitamente las variables categóricas para evitar que
    # departamentos o carreteras se interpreten accidentalmente como números.
    categorical_names = {
        "DEPARTAMENTO", "REGION", "REGIÓN", "CARRETERA",
        "TIPO_DE_VEHÍCULO", "TIPO_DE_VEHICULO", "TIPO DE VEHÍCULO"
    }
    cat = [c for c in features if c in categorical_names or
           pd.api.types.is_object_dtype(X[c]) or
           pd.api.types.is_string_dtype(X[c]) or
           isinstance(X[c].dtype, pd.CategoricalDtype)]
    num = [c for c in features if c not in cat]

    for c in cat:
        X[c] = X[c].fillna("SIN_DATO").astype(str)
    for c in num:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        X[c] = X[c].fillna(X[c].median())

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=2), cat),
        ("num", StandardScaler(), num)
    ])
    model = Pipeline([
        ("prep", pre),
        ("knn", KNeighborsClassifier(n_neighbors=k, weights="distance"))
    ])

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=.25, random_state=42, stratify=y
    )
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)

    metrics = {
        "Accuracy": accuracy_score(yte, pred),
        "Precision_macro": precision_score(yte, pred, average="macro", zero_division=0),
        "Recall_macro": recall_score(yte, pred, average="macro", zero_division=0),
        "F1_macro": f1_score(yte, pred, average="macro", zero_division=0),
        "Registros_entrenamiento": len(Xtr),
        "Registros_prueba": len(Xte),
        "Variables_predictoras": ", ".join(features),
        "Definicion_objetivo": "Leve: 1-10; Moderado: 11-20; Alto: >20 km/h"
    }
    predictions = pd.DataFrame({"Real": yte, "Predicho": pred})
    return model, metrics, predictions


def robustness_kmeans(df, k=5, sample_size=5000, noise_fraction=.30):
    """
    Compara clústeres esféricos antes y después de degradar el 30%
    de los registros espaciales de una muestra. Se reporta ARI.
    """
    s = df.sample(min(sample_size, len(df)), random_state=42).copy()
    original = s[["LATITUD", "LONGITUD"]].to_numpy()
    base = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(
        latlon_to_unit_sphere(original)
    )

    perturbed = original.copy()
    n = max(1, int(len(perturbed) * noise_fraction))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(perturbed), n, replace=False)

    # Corrupción severa controlada: sustituye el par latitud/longitud
    # del 30% de registros por coordenadas válidas de otros registros.
    # Así se conserva el rango geográfico observado, pero se rompe la
    # correspondencia entre infracción y ubicación.
    replacement_idx = rng.choice(len(original), n, replace=False)
    perturbed[idx] = original[replacement_idx]

    altered = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(
        latlon_to_unit_sphere(perturbed)
    )
    return adjusted_rand_score(base, altered), len(s), n


def distance_demo(lat1=-12.0464, lon1=-77.0428,
                  lat2=-13.1631, lon2=-72.5450):
    # Distancia euclidiana en grados: solo se muestra como demostración
    # de por qué no es una medida métrica adecuada para lat/lon.
    euclidean_deg = float(np.sqrt((lat2-lat1)**2 + (lon2-lon1)**2))
    dlat = np.radians(lat2-lat1)
    dlon = np.radians(lon2-lon1)
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    a = np.sin(dlat/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlon/2)**2
    hav_km = EARTH_RADIUS_KM * 2*np.arcsin(np.sqrt(a))
    return euclidean_deg, float(hav_km)
