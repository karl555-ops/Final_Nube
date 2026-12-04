from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "permisos_generacion_energia.csv"
MODEL_PATH = BASE_DIR / "modelo_tecnologia_energia.pkl"
NOMBRES = {
    "capacidad_autorizada": "Capacidad autorizada (MW)",
    "generacion_estimada": "Generación estimada (GWh)",
    "inversion": "Inversión declarada (millones, según fuente)",
    "anio_otorgamiento": "Año de otorgamiento",
    "energetico": "Energético",
    "act_eco": "Actividad económica",
    "modalidad": "Modalidad del permiso",
    "entidad": "Entidad federativa",
    "estatus": "Estatus del permiso",
}

st.set_page_config(page_title="Energía | Castillo y Verdugo", page_icon="⚡", layout="wide")
st.title("⚡ Radar de permisos de generación eléctrica")
st.caption("CASTILLO Y VERDUGO · Categoría Energía · Datos abiertos de la Comisión Nacional de Energía")

@st.cache_data
def cargar_csv():
    return pd.read_csv(CSV_PATH, encoding="utf-8-sig")

@st.cache_resource
def cargar_paquete():
    return joblib.load(MODEL_PATH)

try:
    datos = cargar_csv()
    paquete = cargar_paquete()
    modelo = paquete["modelo"]
except Exception as exc:
    st.error(f"No se pudo cargar el dataset o el modelo: {exc}")
    st.info("Ejecuta `python entrenar.py` desde la carpeta del proyecto.")
    st.stop()

st.markdown("La aplicación estima la **tecnología de generación** asociada a un permiso a partir de sus características declaradas. Es una clasificación exploratoria, no una evaluación de viabilidad ni una recomendación para autorizar proyectos.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Permisos en la fuente", f"{len(datos):,}")
col2.metric("Clases del modelo", len(paquete["clases"]))
col3.metric("Accuracy holdout", f"{paquete['accuracy']:.1%}", help="Partición estratificada reservada (20%), random_state=42")
col4.metric("Registros entrenados", f"{paquete['n_entrenamiento']:,}")

st.subheader("Explora el registro")
f1, f2 = st.columns(2)
with f1:
    entidades = ["Todas"] + sorted(datos["entidad"].dropna().astype(str).unique().tolist())
    entidad = st.selectbox("Entidad federativa", entidades)
with f2:
    tecnologias = ["Todas"] + sorted(datos["tecnologia"].dropna().astype(str).unique().tolist())
    tecnologia = st.selectbox("Tecnología registrada", tecnologias)
filtrado = datos.copy()
if entidad != "Todas":
    filtrado = filtrado[filtrado["entidad"] == entidad]
if tecnologia != "Todas":
    filtrado = filtrado[filtrado["tecnologia"] == tecnologia]
st.dataframe(filtrado[["permisionario", "entidad", "energetico", "tecnologia", "capacidad_autorizada", "generacion_estimada", "estatus"]].head(100), use_container_width=True, hide_index=True)

v1, v2 = st.columns(2)
with v1:
    conteo = datos["tecnologia"].fillna("Sin dato").value_counts().head(12).rename_axis("Tecnología").reset_index(name="Permisos")
    st.plotly_chart(px.bar(conteo, x="Permisos", y="Tecnología", orientation="h", title="Tecnologías más frecuentes", color="Permisos", color_continuous_scale="Teal"), use_container_width=True)
with v2:
    cap = datos.copy()
    cap["capacidad_autorizada"] = pd.to_numeric(cap["capacidad_autorizada"], errors="coerce")
    por_estado = cap.groupby("entidad", as_index=False)["capacidad_autorizada"].sum().sort_values("capacidad_autorizada", ascending=False).head(12)
    st.plotly_chart(px.bar(por_estado, x="entidad", y="capacidad_autorizada", title="Capacidad autorizada registrada por entidad (MW)"), use_container_width=True)

st.divider()
st.subheader("Estimación para un perfil de permiso")
st.caption("Ajusta los datos de entrada. El modelo muestra las clases con mayor probabilidad; la estimación depende de los patrones históricos del CSV.")

@st.cache_data
def catalogos(df):
    cols = ["energetico", "act_eco", "modalidad", "entidad", "estatus"]
    return {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in cols}

opciones = catalogos(datos)
with st.form("perfil_permiso"):
    a, b, c = st.columns(3)
    with a:
        capacidad = st.number_input("Capacidad autorizada (MW)", min_value=0.0, max_value=5000.0, value=10.0, step=1.0)
        generacion = st.number_input("Generación estimada (GWh)", min_value=0.0, max_value=50000.0, value=25.0, step=1.0)
        inversion = st.number_input("Inversión declarada", min_value=0.0, value=10.0, step=1.0, help="Unidad tal como aparece en el CSV.")
    with b:
        anio = st.number_input("Año de otorgamiento", min_value=1960, max_value=2035, value=2020, step=1)
        energetico = st.selectbox("Energético", opciones["energetico"])
        actividad = st.selectbox("Actividad económica", opciones["act_eco"])
    with c:
        modalidad = st.selectbox("Modalidad", opciones["modalidad"])
        entidad_sel = st.selectbox("Entidad", opciones["entidad"])
        estatus = st.selectbox("Estatus", opciones["estatus"])
    enviar = st.form_submit_button("Estimar tecnología", type="primary")

if enviar:
    fila = pd.DataFrame([{
        "capacidad_autorizada": capacidad,
        "generacion_estimada": generacion,
        "inversion": inversion,
        "anio_otorgamiento": anio,
        "energetico": energetico,
        "act_eco": actividad,
        "modalidad": modalidad,
        "entidad": entidad_sel,
        "estatus": estatus,
    }])
    pred = modelo.predict(fila)[0]
    prob = modelo.predict_proba(fila)[0]
    clases = modelo.named_steps["clasificador"].classes_
    confianza = float(prob[list(clases).index(pred)])
    st.success(f"Tecnología estimada: **{pred}** · probabilidad del modelo: **{confianza:.1%}**")
    top = pd.DataFrame({"Tecnología": clases, "Probabilidad": prob}).sort_values("Probabilidad", ascending=False).head(8)
    st.plotly_chart(px.bar(top.sort_values("Probabilidad"), x="Probabilidad", y="Tecnología", orientation="h", title="Probabilidades estimadas"), use_container_width=True)
    with st.expander("¿Cómo interpretar este resultado?"):
        st.write("La probabilidad representa la distribución interna de votos del bosque aleatorio. No está calibrada como probabilidad física y no prueba que el permiso opere con esa tecnología. Revise el registro y las fuentes oficiales antes de tomar decisiones.")

st.divider()
st.subheader("Recomendación energética con IA")
st.caption("Groq genera una lectura orientativa basada en la predicción y el contexto de la fuente. No sustituye análisis técnico, regulatorio ni ambiental.")


def recomendacion_groq(prediccion, entradas, confianza):
    try:
        api_key = st.secrets["GROQ_API_KEY"]
        from groq import Groq
        cliente = Groq(api_key=api_key)
        disponibles = [m.id for m in cliente.models.list().data if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed"])]
        if not disponibles:
            return "No hay modelos de chat activos disponibles para esta cuenta."
        modelo_chat = next((m for m in disponibles if "llama" in m.lower()), disponibles[0])
        prompt = ("En español, explica en 3 puntos breves una recomendación estratégica y de impacto social para revisar un permiso de generación eléctrica. "
                  "Incluye acceso confiable a electricidad, impactos locales y necesidad de validar la información con autoridades y comunidades. "
                  "No afirmes que la predicción sea causal ni inventes cifras. "
                  f"Predicción exploratoria: {prediccion}; confianza interna: {confianza:.1%}; perfil: {entradas.to_dict(orient='records')[0]}")
        res = cliente.chat.completions.create(model=modelo_chat, messages=[
            {"role": "system", "content": "Eres analista de energía pública en México. Das recomendaciones prudentes, inclusivas y basadas solo en los datos proporcionados."},
            {"role": "user", "content": prompt}], temperature=0.2, max_tokens=450)
        return res.choices[0].message.content
    except Exception as exc:
        return f"Groq no está disponible ({exc.__class__.__name__}). El resultado predictivo sigue disponible. Configura `GROQ_API_KEY` en los secretos de Streamlit para habilitar recomendaciones generativas."

if enviar:
    st.markdown(recomendacion_groq(pred, fila, confianza))

with st.expander("Fuente, variables y alcance"):
    st.markdown("**Fuente:** Comisión Nacional de Energía, conjunto *Electricidad*, recurso histórico de permisos de generación (1963–enero de 2026), publicado en datos.gob.mx. Licencia indicada en el portal: Creative Commons Attribution 4.0.")
    st.markdown("**Objetivo:** tecnología del permiso. **Entradas:** capacidad autorizada, generación estimada, inversión, año, energético, actividad económica, modalidad, entidad y estatus. Se excluyó el número/nombre del permisionario y el campo tecnología no forma parte de las entradas. Se omitieron registros sin tecnología y clases con menos de 20 ejemplos tras agrupar variantes tipográficas evidentes.")
    st.markdown("**Alcance:** la accuracy es una partición aleatoria de registros y puede ser optimista si hay permisos relacionados en ambos conjuntos. Los resultados son exploratorios, no pronósticos de producción eléctrica.")
    st.markdown("[Consultar recurso oficial en datos.gob.mx](https://www.datos.gob.mx/dataset/electricidad/resource/621a9fce-6eee-4d4e-98a7-be7a384d7307)")
