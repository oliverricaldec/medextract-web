# MedExtract Web

**Demo en línea:** https://oliverj1411-medextract.static.hf.space (los modelos corren en el navegador del visitante)

Interfaz web para los modelos NER médicos del notebook `MedExtract_APF1_APF2_APF3_BETO_CRF.ipynb`.

## Dos versiones

| Versión | Dónde corre | Cómo |
|---|---|---|
| `web_estatica/` | En el navegador (Hugging Face Space estático, gratis) | APF3 exportado a ONNX int8 (110 MB, F1 0.692) + ONNX Runtime Web |
| `app.py` + `static/` | En tu PC (Flask) | Modelo original en PyTorch (F1 0.702), `iniciar.bat` |

Para volver a publicar la demo: `python exportar_navegador.py` y luego `python subir_a_huggingface.py`
(requiere `hf auth login --token ...`). Los modelos exportados están en
https://huggingface.co/oliverj1411/medextract-modelos.
Detecta en textos clínicos en español tres tipos de entidad: **PROBLEM**, **TREATMENT** y **TEST**.

### Demo pública: Resumen de expediente clínico (`web_estatica/`)

Pensada para el médico que recibe una historia clínica larga:
- Pega el texto, abre o arrastra un `.txt`, o prueba con el ejemplo (paciente ficticio).
- Resumen de problemas, tratamientos y pruebas sin repeticiones, con el número de menciones.
- Los términos negados o descartados («niega fiebre», «sin edemas», «se descarta…») aparecen aparte (reglas sobre la oración).
- Clic en un término para saltar a cada mención en el texto; filtros por tipo.
- Copiar resumen, imprimir / PDF y descargar CSV.
- Post-procesado de la salida del modelo: une fragmentos, quita encabezados, separa enumeraciones y corrige el tipo con un vocabulario clínico básico.

**Medición de la limpieza** (`pruebas/exportar_test_navegador.py` + `pruebas/evaluar_limpieza.js`, 600 oraciones de test, F1 estricto por palabras):

| | PROBLEM | TREATMENT | TEST | F1 micro |
|---|---|---|---|---|
| Modelo solo (ONNX int8) | 0.715 | 0.664 | 0.513 | 0.690 |
| Modelo + limpieza | 0.715 | 0.665 | 0.506 | 0.690 |

La limpieza es neutra en el test (cada regla mueve ±0.002 como mucho); su objetivo es la legibilidad en notas clínicas largas.
La primera versión bajaba el F1 a 0.492 (quitaba artículos que el dataset incluye en el término y unía términos distintos); se corrigió.
Negaciones: el dataset no las etiqueta, se revisaron a mano. Se detectan 22; las 18 de frases legibles son correctas
y las otras 4 caen en frases desordenadas del dataset. La versión anterior marcaba 60, de las que solo ~45 % eran correctas.

### Versión local de evaluación (`app.py` + `static/`)

Funciones:
- Resaltado de entidades en el texto, por colores.
- Lista de entidades agrupadas por tipo y conteo.
- Comparación lado a lado de APF1 / APF2 / APF3 (marca varios modelos).
- Etiqueta BIOES por palabra.
- Descarga de resultados en CSV o JSON.
- Tabla con las métricas de test obtenidas en el notebook.

## Estructura

```
app.py                   servidor Flask (API + página)
medextract.py            carga de modelos e inferencia (mismo código del notebook)
static/index.html        interfaz
datos.py                 particiones y métricas estrictas (iguales al notebook)
entrenar_apf1_local.py   entrena APF1 en tu PC (sin Colab)
entrenar_apf3_local.py   entrena APF3 en tu PC con GPU
iniciar.bat              abre la web con doble clic
exportar_desde_colab.py  celda para exportar los modelos desde Colab
modelos/                 aquí van los modelos
```

## Resultados (test reservado, 600 oraciones, F1 estricto micro)

| Modelo | F1 |
|---|---|
| APF1 · CRF + rasgos manuales | 0.540 |
| APF2 · BETO fine-tuned (Colab) | 0.684 |
| **APF3 · BETO + CRF neuronal** | **0.702** |

APF3 se entrenó en local (RTX 4060 Ti, ~10 min) con 3 semillas; la mejor por validación fue la 62
(F1 val medio 0.747 ± 0.002). Detalle completo en `modelos/metricas_apf3.json` y `entrenamiento_apf3.log`.

## Uso rápido

Doble clic en **`iniciar.bat`** (la primera vez instala todo). Se abre http://localhost:5000

El modelo APF3 (`modelos/apf3_beto_crf.pt`, 440 MB) no está en GitHub por su tamaño:
si clonas el repo en otra PC, regenéralo con `python entrenar_apf3_local.py` (requiere GPU NVIDIA).

## Puesta en marcha manual

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Opción rápida: solo APF1 (CPU, ~2 min)

```powershell
python entrenar_apf1_local.py
python app.py
```

Abre http://localhost:5000

### Opción completa: APF1 + APF2 + APF3 desde Colab

1. En Colab, después de entrenar, pega y ejecuta el contenido de `exportar_desde_colab.py` en una celda nueva.
2. Descomprime `modelos_medextract.zip` dentro de `modelos/`:
   ```
   modelos/crf_rasgos_manuales.joblib
   modelos/apf2_beto_finetuned/   (config.json, model.safetensors, tokenizer...)
   modelos/apf3_beto_crf.pt
   ```
3. Instala también `torch` y `transformers` (`pip install torch transformers`).
4. `python app.py`

La web solo carga los modelos que encuentre; si falta alguno, simplemente no aparece.
APF2/APF3 funcionan en CPU (≈0.1–0.5 s por oración).

## API

`POST /api/analizar`

```json
{ "texto": "El paciente presenta diabetes...", "modelos": ["apf1", "apf2"] }
```

Respuesta: por cada modelo, `tokens` (palabra, posición, etiqueta BIOES) y `entidades` (tipo, texto, inicio, fin).

`GET /api/modelos` lista los modelos cargados.

## Notas

- El texto se separa por espacios (igual que `texto.split()` en el notebook) y se divide en oraciones
  por `. ! ? ;` porque los modelos se entrenaron con oraciones cortas.
- Si el modelo produce una secuencia BIOES inválida (p. ej. `I-` sin `B-`), la web igual agrupa la entidad
  para no perderla.
- Proyecto académico: no usar para decisiones médicas reales.
