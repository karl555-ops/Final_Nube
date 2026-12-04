# Radar de permisos de generación eléctrica — Castillo y Verdugo

Módulo de la categoría **Energía** asignada al equipo CASTILLO Y VERDUGO. Clasifica la tecnología de generación asociada a un permiso y presenta visualizaciones e interpretación con IA opcional.

## Dataset

`permisos_generacion_energia.csv` es el recurso histórico de permisos de generación eléctrica de la Comisión Nacional de Energía (1963–enero de 2026), consultado desde la API de datos.gob.mx. Contiene 2,540 registros. Recurso: [datos.gob.mx](https://www.datos.gob.mx/dataset/electricidad/resource/621a9fce-6eee-4d4e-98a7-be7a384d7307). Licencia indicada por el portal: CC BY 4.0.

La variable objetivo es `tecnologia`. Las entradas predictoras son capacidad autorizada, generación estimada, inversión, año de otorgamiento, energético, actividad económica, modalidad, entidad y estatus. Se excluyen registros sin tecnología y clases con menos de 20 ejemplos; se agrupan variantes tipográficas evidentes de la misma tecnología.

## Instalar y ejecutar

```bash
python -m pip install -r requirements.txt
python entrenar.py
streamlit run app.py
```

El entrenamiento usa un split estratificado 80/20 (random_state=42), muestra `accuracy_score` y detiene la ejecución si el resultado es menor a 80%. El modelo final se guarda en `modelo_tecnologia_energia.pkl`.

## Groq API

Para uso local, copia `.streamlit/secrets.toml.example` a `.streamlit/secrets.toml` y agrega tu clave `GROQ_API_KEY`. En Streamlit Community Cloud agrega la misma clave en **Settings → Secrets**. La app consulta la lista de modelos activa de la cuenta y elige uno de chat disponible; si falta la clave o falla la llamada, la predicción ML continúa funcionando.

## Despliegue

Sube esta carpeta a un repositorio GitHub y crea una app en Streamlit Community Cloud apuntando a `app.py`. No publiques `secrets.toml` ni la clave API. El `.gitignore` excluye secretos y entornos virtuales.

## Limitaciones

La clasificación describe patrones históricos de permisos. La accuracy aleatoria puede ser optimista si existen permisos relacionados entre entrenamiento y prueba. La probabilidad del bosque no está calibrada como probabilidad física. No debe utilizarse como dictamen regulatorio, ambiental o de inversión.
