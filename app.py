
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from modules.data import load_default_data, read_csv_flexible, clean_1921, clean_2022
from modules.models import run_kmeans, run_agnes, run_knn, robustness_kmeans, distance_demo

st.set_page_config(page_title="SUTRAN ML Analyzer", page_icon="🚦", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] {background: #101827;}
.metric-card {border:1px solid #29364a; border-radius:12px; padding:14px;}
.small-note {color:#9aa8ba; font-size:0.88rem;}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🚦 SUTRAN ML Analyzer")
st.sidebar.caption("Analítica espacial de excesos de velocidad")
page = st.sidebar.radio("NAVEGACIÓN", [
    "Dashboard", "Datos y preprocesamiento", "Análisis espacial",
    "Modelos de Machine Learning", "Evaluación y robustez", "Distancias geográficas"
])
st.sidebar.divider()
st.sidebar.caption("Caso 9 · SUTRAN · Perú")

@st.cache_data(show_spinner=False)
def load_data():
    return load_default_data()

d1_raw, d2_raw = load_data()
if d1_raw is None or d2_raw is None:
    st.error("No se encontraron los CSV en la carpeta data/. Verifica que estén incluidos.")
    st.stop()

d1 = clean_1921(d1_raw)
d2 = clean_2022(d2_raw)

st.title("SUTRAN ML Analyzer")
st.caption("Clústeres espaciales de excesos de velocidad en la Red Vial Nacional")

if page == "Dashboard":
    st.subheader("Panel general")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Registros 2019–2021", f"{len(d1_raw):,}")
    c2.metric("Registros 2022", f"{len(d2_raw):,}")
    c3.metric("Total de registros", f"{len(d1_raw)+len(d2_raw):,}")
    c4.metric("Registros georreferenciados válidos", f"{len(d1):,}")
    a,b = st.columns(2)
    with a:
        st.markdown("#### Excesos por región (2019–2021)")
        if "REGION" in d1.columns:
            counts = d1["REGION"].value_counts().head(12).rename_axis("Región").reset_index(name="Registros")
            st.plotly_chart(px.bar(counts, x="Registros", y="Región", orientation="h", template="plotly_dark"), use_container_width=True)
    with b:
        st.markdown("#### Excesos por departamento (2022)")
        col = "DEPARTAMENTO" if "DEPARTAMENTO" in d2.columns else None
        if col:
            counts = d2[col].value_counts().head(12).rename_axis("Departamento").reset_index(name="Registros")
            st.plotly_chart(px.bar(counts, x="Registros", y="Departamento", orientation="h", template="plotly_dark"), use_container_width=True)
    st.warning("Limitación de los datos: los archivos proporcionados no incluyen hora de detección. Por ello, el análisis horario exacto no puede realizarse; sí se puede analizar por fecha, día de semana y mes cuando la fecha está disponible.")

elif page == "Datos y preprocesamiento":
    st.subheader("Exploración y calidad de datos")
    chosen = st.radio("Dataset", ["2019–2021", "2022"], horizontal=True)
    raw, clean = (d1_raw,d1) if chosen=="2019–2021" else (d2_raw,d2)
    c1,c2,c3 = st.columns(3)
    c1.metric("Filas originales", f"{len(raw):,}")
    c2.metric("Columnas", len(raw.columns))
    c3.metric("Filas tras limpieza básica", f"{len(clean):,}")
    st.markdown("#### Vista previa")
    st.dataframe(raw.head(20), use_container_width=True)
    st.markdown("#### Tipos de datos")
    types = pd.DataFrame({"Variable":raw.columns, "Tipo":raw.dtypes.astype(str).values})
    st.dataframe(types, use_container_width=True, hide_index=True)
    st.markdown("#### Valores faltantes")
    miss = pd.DataFrame({"Variable":raw.columns, "Faltantes":raw.isna().sum().values,
                         "Porcentaje (%)":(raw.isna().mean()*100).round(2).values})
    st.dataframe(miss, use_container_width=True, hide_index=True)
    st.metric("Filas duplicadas exactas", f"{raw.duplicated().sum():,}")
    st.markdown("#### Estadística descriptiva")
    st.dataframe(raw.describe(include="all").T, use_container_width=True)
    numeric = raw.select_dtypes(include="number")
    if numeric.shape[1] >= 2:
        st.markdown("#### Matriz de correlación (variables numéricas)")
        corr = numeric.corr(numeric_only=True)
        corr_fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                             zmin=-1, zmax=1, aspect="auto",
                             title="Correlación de Pearson")
        st.plotly_chart(corr_fig, use_container_width=True)
    else:
        st.info("No hay suficientes variables numéricas para calcular una matriz de correlación.")
    st.download_button("Descargar dataset limpio", clean.to_csv(index=False).encode("utf-8"),
                       file_name=f"sutran_{chosen.replace('–','_')}_limpio.csv", mime="text/csv")
    st.caption("La limpieza básica convierte variables numéricas y fechas, elimina filas sin datos esenciales y, para 2019–2021, valida coordenadas dentro del rango geográfico aproximado del Perú. No modifica los CSV originales.")

elif page == "Análisis espacial":
    st.subheader("Distribución geográfica de infracciones")
    st.caption("Se utiliza 2019–2021 porque es el único archivo que contiene latitud y longitud.")
    k = st.slider("Número de clústeres (K)", 2, 10, 5)
    n = st.select_slider("Muestra para K-Means", options=[2000,5000,10000,20000], value=10000)
    if st.button("Ejecutar K-Means", type="primary"):
        with st.spinner("Calculando clústeres..."):
            clustered, metrics = run_kmeans(d1, k=k, sample_size=n)
            st.session_state["kmeans_result"] = clustered
            st.session_state["kmeans_metrics"] = metrics
    if "kmeans_result" in st.session_state:
        clustered = st.session_state["kmeans_result"]
        st.markdown("#### Métricas del modelo")
        st.json(st.session_state["kmeans_metrics"])
        st.caption("La asignación principal usa K-Means sobre XYZ de esfera unitaria. La métrica Silhouette se calcula con distancias Haversine en una submuestra.")
        st.markdown("#### Mapa de clústeres")
        fig = px.scatter_geo(clustered, lat="LATITUD", lon="LONGITUD", color=clustered["CLUSTER"].astype(str),
                             hover_name="CARRETERA" if "CARRETERA" in clustered else None,
                             scope="south america", projection="natural earth",
                             title="Clústeres geográficos de excesos de velocidad",
                             template="plotly_dark", opacity=.65)
        fig.update_geos(fitbounds="locations", visible=True)
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Descargar resultados K-Means", clustered.to_csv(index=False).encode("utf-8"),
                           "resultados_kmeans.csv", "text/csv")
    st.divider()
    st.markdown("#### Clustering jerárquico AGNES")
    st.warning("AGNES calcula una matriz de distancias cuadrática. Para controlar memoria y tiempo se utiliza una muestra limitada de hasta 1,200 registros.")
    na = st.slider("Registros para AGNES", 300, 1200, 1000, step=100)
    if st.button("Ejecutar AGNES"):
        with st.spinner("Calculando distancias Haversine y agrupamiento jerárquico..."):
            ag, met = run_agnes(d1, k=k, sample_size=na)
            st.session_state["agnes_result"] = ag
            st.session_state["agnes_metrics"] = met
    if "agnes_result" in st.session_state:
        st.json(st.session_state["agnes_metrics"])
        ag = st.session_state["agnes_result"]
        fig = px.scatter_geo(ag, lat="LATITUD", lon="LONGITUD", color=ag["CLUSTER"].astype(str),
                             scope="south america", template="plotly_dark", title="Clústeres AGNES (Haversine)")
        fig.update_geos(fitbounds="locations")
        st.plotly_chart(fig, use_container_width=True)

elif page == "Modelos de Machine Learning":
    st.subheader("Entrenamiento y comparación de modelos")
    st.markdown("#### KNN — clasificación de severidad del exceso (dataset 2022)")
    st.write("La etiqueta se deriva del exceso detectado menos el límite permitido: leve (1–10 km/h), moderado (11–20 km/h) y alto (>20 km/h). Las variables predictoras excluyen la velocidad detectada para evitar fuga directa del objetivo.")
    kval = st.slider("Número de vecinos K", 1, 15, 5)
    if st.button("Entrenar KNN", type="primary"):
        try:
            with st.spinner("Entrenando y evaluando KNN..."):
                model, metrics, pred = run_knn(d2, k=kval)
                st.session_state["knn_metrics"] = metrics
                st.session_state["knn_predictions"] = pred
            st.success("KNN entrenado correctamente.")
        except Exception as e:
            st.error(f"No se pudo entrenar KNN: {e}")
    if "knn_metrics" in st.session_state:
        st.markdown("#### Métricas de clasificación")
        st.dataframe(pd.DataFrame([st.session_state["knn_metrics"]]), use_container_width=True)
        st.markdown("#### Muestra de predicciones")
        st.dataframe(st.session_state["knn_predictions"].head(30), use_container_width=True)
    st.divider()
    st.markdown("#### Nota metodológica")
    st.write("K-Means y AGNES son métodos no supervisados de agrupamiento; KNN es supervisado. Por tanto, no deben compararse como si resolvieran la misma tarea ni evaluarse con una única métrica común. Se reportan métricas de agrupamiento para los dos primeros y métricas de clasificación para KNN.")

elif page == "Evaluación y robustez":
    st.subheader("Análisis de perturbación y robustez")
    st.write("Se degrada la disponibilidad/calidad espacial del 30% de los registros de una muestra: sus pares latitud-longitud se sustituyen por coordenadas válidas de otros registros. Se compara la asignación original y perturbada de K-Means esférico mediante Adjusted Rand Index (ARI).")
    k = st.slider("Número de clústeres", 2, 10, 5, key="robust_k")
    n = st.slider("Tamaño de muestra", 1000, 10000, 5000, step=1000)
    if st.button("Simular perturbación del 30%", type="primary"):
        with st.spinner("Ejecutando experimento de robustez..."):
            ari, total, changed = robustness_kmeans(d1, k=k, sample_size=n, noise_fraction=.30)
            st.session_state["robust_result"] = (ari,total,changed)
    if "robust_result" in st.session_state:
        ari,total,changed = st.session_state["robust_result"]
        c1,c2,c3 = st.columns(3)
        c1.metric("ARI", f"{ari:.4f}")
        c2.metric("Registros de muestra", f"{total:,}")
        c3.metric("Coordenadas perturbadas", f"{changed:,}")
        st.write("Interpretación: ARI cercano a 1 indica que las agrupaciones se conservaron; cercano a 0 indica concordancia similar al azar. Un valor bajo evidencia sensibilidad a la perturbación aplicada.")
    st.info("La perturbación es una simulación experimental controlada, no una falla observada en el sistema real. Se altera únicamente una copia de la muestra. ARI cercano a 1 indica estabilidad; cercano a 0 indica que la concordancia entre agrupaciones se aproxima al azar.")

elif page == "Distancias geográficas":
    st.subheader("Distancia euclidiana vs. Haversine")
    st.write("Las coordenadas de latitud y longitud están expresadas en grados. La distancia euclidiana directa sobre esos grados no representa una distancia métrica uniforme en toda la superficie terrestre. Por ello, se compara la referencia incorrecta en grados con Haversine y se utiliza una representación XYZ de esfera unitaria para K-Means.")
    euc, hav = distance_demo()
    c1,c2 = st.columns(2)
    c1.metric("Euclidiana directa", f"{euc:.4f} grados")
    c2.metric("Haversine", f"{hav:,.2f} km")
    st.caption("Ejemplo ilustrativo entre Lima y Cusco. La cifra euclidiana está en grados y no debe interpretarse como kilómetros.")
    st.markdown("#### Fórmula de Haversine")
    st.latex(r"a=\sin^2(\frac{\Delta\varphi}{2})+\cos(\varphi_1)\cos(\varphi_2)\sin^2(\frac{\Delta\lambda}{2})")
    st.latex(r"d=2R\arcsin(\sqrt{a})")
    st.write("R = 6,371.0088 km; las coordenadas deben convertirse previamente de grados a radianes.")
    st.markdown("#### Comparación experimental")
    st.write("La distancia euclidiana directa sobre latitud/longitud se muestra únicamente como referencia conceptual y no se interpreta en kilómetros. AGNES utiliza una matriz Haversine. K-Means utiliza coordenadas XYZ de una esfera unitaria: la distancia de cuerda entre puntos es monotónica con el ángulo central, por lo que evita tratar grados de latitud y longitud como ejes cartesianos equivalentes.")
    st.info("La conversión XYZ es una adaptación práctica para K-Means; no equivale a ejecutar K-Means con una métrica Haversine exacta. AGNES sí utiliza distancias Haversine precomputadas.")

st.sidebar.divider()
st.sidebar.caption("Prototipo académico · Datos SUTRAN")
