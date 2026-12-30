# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Qué es

TFM: plataforma para fundaciones de inclusión social que ayuda a insertar laboralmente a personas en riesgo de exclusión (incluidas personas que han estado en prisión). Se sube un CV, se extraen los datos, un técnico los completa, un modelo estima la empleabilidad y se cruza a los candidatos con ofertas.

Es **un solo proyecto en dos repos**. Un cambio de contrato en uno obliga a revisar el otro:

| | Ruta | Stack | Despliegue |
|---|---|---|---|
| Back (este repo) | `C:\Nicolas\Visual-practicas\TFM-insercion_social\microservices-mono-tfm` | FastAPI, scikit-learn, API de Claude | Render (`Procfile`) |
| Front | `C:\Nicolas\Visual-practicas\TFM-insercion_social_front\cv-processing-tfm` | Next.js 16, React 19, Prisma 7, Zod | Vercel |

Ambos usan la misma base PostgreSQL en Neon. El código, los comentarios y la interfaz están en español.

## Comandos

Back:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload      # http://127.0.0.1:8000, Swagger en /docs
```

Lanzar siempre desde la raíz: `data/*.json` se abre con rutas relativas.

Front:

```bash
pnpm install
pnpm dev                       # http://localhost:3000
pnpm build
npx prisma generate            # regenera generated/prisma tras tocar schema.prisma
```

No hay tests en ninguno de los dos repos; el back se ha probado a mano con Postman. `pnpm lint` está definido, pero `eslint` no figura en las dependencias.

Variables de entorno (`.env`):
- Back: `DATABASE_URL_PYTHON` (driver asyncpg; el SSL se configura en `db/session.py`, no con `sslmode` en la URL), `ANTHROPIC_API_KEY`. `HF_API_TOKEN` es de la versión anterior y ya no se usa.
- Front: `DATABASE_URL`, `API_BASE_URL` (URL del back, por defecto `http://127.0.0.1:8000`), `NEXT_PUBLIC_SITE_URL` (URL del propio front).

## Arquitectura

**El front es el dueño de los datos.** Crea y modifica las tablas `candidates` y `offers` con Prisma desde `app/api/*`. El back solo las **lee** (SQLAlchemy async) para el matching. Los diccionarios `*_db` de `main.py` son memoria volátil que nadie lee.

La fuente de verdad del esquema es `prisma/schema.prisma` (front). Los modelos SQLAlchemy de `models/*/model.py` son copias parciales y no coinciden del todo: `Offer.id` es UUID en Prisma e `Integer` en SQLAlchemy, y `Candidate.raw_cv` no existe en la base. La única migración de Prisma está desfasada respecto al esquema.

Los "microservicios" son endpoints de una sola app FastAPI. El navegador nunca los llama: pasan por server actions en `services/cvServices.ts`.

| Endpoint | Lo dispara | Qué hace | Técnica |
|---|---|---|---|
| `POST /extract-cv-data` | Subir CV en `/` | Texto del PDF/DOCX/TXT → `ExtractedCVData` | pdfplumber / python-docx + Claude Opus |
| `POST /process-candidate-data` | "Evaluar Empleabilidad" en `/` y `/candidates`; "Re-Analizar" en `/cv-extracted/[id]` | Score, puestos recomendados, áreas de mejora y preguntas | Random Forest + reglas |
| `POST /offer-matcher` | Candidato → ofertas, en `/candidates` | Ofertas activas y vigentes puntuadas | Claude Haiku |
| `POST /candidate-matcher` | "Buscar Matches" en `/ofertas` | Todos los candidatos puntuados (máx. 10) | Claude Haiku |

Flujo de un candidato (`app/page.tsx`): subir → `ready_for_review` → el técnico completa los datos sociolaborales → `createCandidate` → `saved` → evaluar → `updateCandidate` guarda los resultados → `approved`. **El back devuelve los resultados y el front los persiste.**

Contratos que hay que mover a la vez: `schemas/*.py` y `OfferMatch*` en `models/offers/model.py` (back) ↔ `types/index.ts`, `schemas/index.ts`, `utils/index.ts` y `prisma/schema.prisma` (front). Las respuestas del back van en snake_case y el front las convierte. El score de empleabilidad va de 0 a 1; `match_percentage` va de 0 a 100 y el front lo divide entre 100.

`main.py` debe importar `db.session` (que ejecuta `load_dotenv()`) antes que los módulos de `models/` que crean `AsyncAnthropic()` al importarse.

`load_offers` solo funciona con `OFFERS_SOURCE = "db"`; el modo `"json"` está anunciado en un comentario, pero devuelve `None`. En candidatos sí funcionan los dos.

## Qué se entrenó y qué no

**Lo único entrenado es el modelo de empleabilidad** (`trained_models/`). El material original son dos notebooks, el dataset (`data_set_extend.xlsx`) y su descripción (`Data_set_info.docx`). Contienen datos personales y de salud: **están en `docs/`, ignorados en `.gitignore`; no subirlos a git ni volcar filas.**

**Reentrenado el 30/12/2026** con scikit-learn 1.8.0 y 69 variables (sin `*_Desconocido`). Métricas vigentes en `trained_models/empleabilidad_metrics.json`. El dataset está en `docs/`, ignorado por git. Para repetirlo, desde la raíz (unos segundos en CPU):

```bash
python -m training.train_employability docs/data_set_extend.xlsx   # --out CARPETA para no pisar trained_models
```

El script reutiliza las funciones de preprocesado de la API, conserva partición e hiperparámetros y quita las variables `*_Desconocido`. Solo sobrescribe los `.joblib` si mejora el F1 del modelo anterior tal como se sirve. La API no necesita cambios: lee la lista de variables de `empleabilidad_features.joblib`. El modelo original sigue en el historial de git.

Datos y objetivo:
- 29.978 candidatos históricos de una fundación, 47 columnas, consolidados de varias tablas de su base. Tras quitar nulos en sexo, objetivo y país quedan 28.893.
- Objetivo `consiguio_trabajo`: "Sí" si algún estado histórico del candidato fue "Trabajando"/"Contratado". 34 % de positivos.
- En el dataset `Sexo` es `M` (mujer) / `V` (varón); el front usa `m` / `h`.
- Solo 108 personas (0,4 %) tienen antecedentes penales. El modelo no representa específicamente a población reclusa.

Entrenamiento original (dic. 2025; el actual conserva partición e hiperparámetros):
- De 192 variables booleanas se eligen las significativas por chi-cuadrado (p < 0,05): 70, más `Edad` y `Num_Idiomas`, 72 features. `Antecedentes_Penales` y `Origen_España` no pasan el filtro: se calculan al servir, pero no afectan al score.
- Partición 80/20 estratificada (`random_state=42`): 23.114 / 5.779. En el notebook de comparación, GridSearchCV de 5 pliegues optimizando F1, con Random Forest, regresión logística y XGBoost.
- **Hay dos versiones del notebook.** `MLI - Supervisado Test modelos FI.ipynb` compara los tres algoritmos y guarda la regresión logística. La copia `… (1).ipynb` entrena directamente el Random Forest y guarda los `.joblib` con los nombres desplegados. Lo desplegado es ese Random Forest (100 árboles, `max_depth=10`, `min_samples_leaf=4`, `min_samples_split=10`, `class_weight="balanced"`), y sus métricas coinciden con las del Random Forest de la comparación.

F1 macro del notebook (train / test): Random Forest 0,596 / 0,579; regresión logística 0,590 / 0,580; XGBoost 0,532 / 0,528.

Medido sobre el `.joblib` original, reconstruyendo la partición del notebook (71 de 72 features coinciden; los empates de rapidfuzz no son deterministas):

| Conjunto de prueba | AUC | F1 macro | Accuracy | Marcados "apto" |
|---|---|---|---|---|
| Modelo tal como se entrenó | 0,689 | 0,579 | 0,579 | 65 % |
| Con el fallo de `*_Desconocido` de la API | 0,673 | 0,530 | 0,532 | 73 % |
| Regla "tiene formación registrada" | 0,624 | 0,528 | 0,532 | 75 % |
| **Modelo actual (reentrenado sin `*_Desconocido`)** | 0,683 | 0,594 | 0,598 | 56 % |

Límites al interpretarlo (la calibración, la fuga y el corte temporal se midieron con el modelo original):
- De los marcados "apto", el 44 % consiguió trabajo (media: 34 %).
- El score no es una probabilidad: por `class_weight="balanced"` sale inflado (0,56 corresponde a una tasa real de 0,41).
- La falta de formación parece indicar una ficha incompleta más que baja empleabilidad.
- `Demandante_Empleo` puede recoger un estado posterior a la contratación (posible fuga de información, sin confirmar).
- Con los candidatos más recientes (último 20 % por Id) el AUC baja a 0,646.

`_transform_data_for_employability_model` replica el preprocesado del cuaderno: normaliza, asigna cada término a una etiqueta de `utils/tags.py` con rapidfuzz (umbral 70), aplica one-hot y reordena según `empleabilidad_features.joblib`. Cambiar `utils/tags.py` cambia las predicciones.

No son modelos entrenados:
- Recomendación de puestos: palabras clave contra `data/puestos_keywords.json` (278 puestos).
- Áreas de mejora: reglas `if`. Preguntas de entrevista: plantillas con `random` (el prompt que se construye solo se imprime).
- Extracción y matching: prompts a Claude, sin fine-tuning.

Evolución de la extracción: NER local de Hugging Face (`mrm8488/bert-spanish-cased-finetuned-ner`) + regex → el mismo NER por la Inference API → Claude, en la rama `change_from_hf_to_atnr`. El matching pasó de reglas con pesos a Claude en la misma rama. La versión anterior sigue en el historial de git.

Código sin uso: `models/cv_summarizer.py` (BART), `utils/job_categories.py`, `utils/standard_*.py` y, en el front, `components/data-review-modal.tsx`.

## Problemas conocidos

Detectados leyendo y ejecutando el código; siguen sin corregir. Tenerlos en cuenta al documentar resultados. Los ya corregidos están al final de la sección.

Afectan al score:
- "ESO", "FP" y "Máster", valores que pide el prompt de extracción, no activan ninguna feature de formación.
- Si falla la predicción, se devuelve 0,5 sin avisar al front.

Afectan a datos o funcionalidad:
- `/candidate-matcher` no consulta formación ni idiomas: Claude los recibe siempre vacíos.
- Las ofertas sin fecha de inicio o fin nunca entran en `/offer-matcher`.
- `/process-candidate-data` devuelve 500 si el candidato no tiene skills (`random.choice` sobre lista vacía).
- El feedback de contratación (`sendFeedback`) está simulado y no se guarda: no hay ciclo de reentrenamiento.
- El `dockerfile` arranca `app.main:app`, pero el módulo es `main:app`.

Corregidos en el back el 30/12/2026:
- `*_Desconocido` nunca se activaba al servir: el modelo reentrenado ya no usa esas variables. Un perfil vacío pasa de 0,54 a 0,44 y deja de salir como "apto".
- `db/session.py` imprimía la URL de la base, con la clave, en los logs.

Pendiente (30/12/2026): rotar la clave de Neon y cambiarla en los dos `.env`, Render (`DATABASE_URL_PYTHON`) y Vercel (`DATABASE_URL`).

Corregidos en el front el 30/12/2026 (comprobar con `git log`/`git status` si ya están en un commit y desplegados):
- El género se envía tal cual; antes todos los hombres se evaluaban como mujeres.
- La discapacidad marcada en las casillas se guarda al crear y llega al modelo; escribir "No" en el texto libre ya no cuenta como discapacidad.
- "Buscando empleo" viene marcado por defecto, como en Prisma; antes se guardaba `false` si no se tocaba.
- "Re-Analizar" envía los datos sociolaborales, igual que la primera evaluación.
- El texto del CV (`raw_text` → `rawText`) se guarda al crear el candidato.
- Ya no se ofrecen `.doc` en CV ni `.xls/.xlsx` en ofertas, que nunca se procesaban.

Los scores guardados antes de estas correcciones y del reentrenamiento no son comparables con los nuevos: hay que volver a evaluar a esos candidatos.

## Datos sensibles

Se tratan antecedentes, discapacidad, órdenes de alejamiento y CV completos. El texto íntegro del CV se envía a la API de Anthropic, y también el nombre de cada candidato en `/candidate-matcher`. No volcar datos reales de la base en logs, documentos ni ejemplos; usar `data/candidates_mock.json`.

## Cuándo hacer `/clear`

Claude no puede ejecutarlo: debe **sugerírselo al usuario** en una línea, al terminar una tarea y nunca a mitad.

Conviene cuando:
- Se cierra un bloque y el siguiente es distinto (p. ej., de corregir el front a reentrenar, o de ahí a redactar el documento del TFM).
- Se han leído muchos archivos o salidas largas que ya no hacen falta.
- Tras dos intentos fallidos con el mismo problema: empezar limpio con lo aprendido.
- La conversación ya se ha compactado y lo que sigue no depende de los detalles anteriores.

No conviene a mitad de un cambio que toca los dos repos, con pruebas en marcha o con decisiones sin anotar. Si la tarea es la misma y solo falta espacio, usar `/compact`.

Antes de sugerirlo, dejar en este archivo lo que la próxima sesión necesite: estado, pendientes, decisiones y métricas. Dar también al usuario una frase para retomar, p. ej. «Lee CLAUDE.md y seguimos con el documento de la data value chain».
