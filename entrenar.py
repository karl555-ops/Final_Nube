from pathlib import Path
import unicodedata
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "permisos_generacion_energia.csv"
MODEL_PATH = BASE_DIR / "modelo_tecnologia_energia.pkl"
FEATURES = ["capacidad_autorizada", "generacion_estimada", "inversion", "anio_otorgamiento", "energetico", "act_eco", "modalidad", "entidad", "estatus"]
NUMERICAS = ["capacidad_autorizada", "generacion_estimada", "inversion", "anio_otorgamiento"]
CATEGORICAS = [c for c in FEATURES if c not in NUMERICAS]


def quitar_acentos(texto):
    return "".join(c for c in unicodedata.normalize("NFKD", str(texto).lower()) if not unicodedata.combining(c))


def normalizar_tecnologia(valor):
    texto = str(valor).strip()
    n = quitar_acentos(texto)
    if not texto or "sin dato" in n:
        return None
    if "combustion interna" in n:
        return "Combustión interna"
    if "fotovoltaic" in n:
        return "Fotovoltaica"
    if "hidro" in n or "hidraul" in n:
        return "Hidroeléctrica"
    if "ciclo combinado" in n:
        return "Ciclo combinado"
    if "termoelectrica" in n:
        return "Termoeléctrica"
    if "cogeneracion eficiente" in n:
        return "Cogeneración eficiente"
    if "cogeneracion" in n:
        return "Cogeneración"
    if "eolica" in n:
        return "Eólica"
    return texto


def preparar_datos(ruta=CSV_PATH):
    df = pd.read_csv(ruta, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df["anio_otorgamiento"] = pd.to_datetime(df["fecha_otorgamiento"], format="mixed", errors="coerce", dayfirst=True).dt.year
    y = df["tecnologia"].fillna("").map(normalizar_tecnologia)
    conteos = y.value_counts()
    clases_validas = conteos[(conteos >= 20) & conteos.index.notna()].index
    mascara = y.isin(clases_validas)
    datos = df.loc[mascara].copy()
    return datos[FEATURES], y.loc[mascara], df


def crear_modelo():
    preprocesador = ColumnTransformer([
        ("numericas", SimpleImputer(strategy="median"), NUMERICAS),
        ("categoricas", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore")
        ), CATEGORICAS),
    ])
    clasificador = RandomForestClassifier(
        n_estimators=350, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1
    )
    return Pipeline([("preparacion", preprocesador), ("clasificador", clasificador)])


def main():
    X, y, bruto = preparar_datos()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    evaluador = crear_modelo()
    evaluador.fit(X_train, y_train)
    pred = evaluador.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    print(f"Registros originales: {len(bruto)}")
    print(f"Registros modelados: {len(X)}")
    print(f"Tecnologías clasificadas: {y.nunique()}")
    print(f"Accuracy holdout (20%): {accuracy:.2%}")
    print(classification_report(y_test, pred, zero_division=0))
    if accuracy < 0.80:
        raise SystemExit("La accuracy no alcanza el mínimo solicitado de 80%.")

    modelo_final = crear_modelo()
    modelo_final.fit(X, y)
    joblib.dump({"modelo": modelo_final, "features": FEATURES, "accuracy": accuracy,
                 "clases": sorted(y.unique()), "n_entrenamiento": len(X)}, MODEL_PATH)
    print(f"Modelo guardado en: {MODEL_PATH}")


if __name__ == "__main__":
    main()

