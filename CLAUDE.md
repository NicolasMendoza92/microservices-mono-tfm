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

Modelo actual por grupos (conjunto de prueba, medido el 31/12/2026):

| Grupo | n | Consiguió trabajo | Marcado "apto" | Recall |
|---|---|---|---|---|
| Con / sin discapacidad (`Minusvalia`) | 141 / 5.638 | 27 % / 34 % | 18 % / 57 % | 34 % / 74 % |
| Mujeres / hombres | 3.675 / 2.104 | 36 % / 31 % | 58 % / 52 % | 74 % / 71 % |
| Demandante de empleo sí / no | 3.043 / 2.736 | 41 % / 26 % | 87 % / 21 % | 93 % / 37 % |

El chi-cuadrado se calculó antes de partir los datos, con el conjunto de prueba incluido.

`_transform_data_for_employability_model` replica el preprocesado del cuaderno: normaliza, asigna cada término a una etiqueta de `utils/tags.py` con rapidfuzz (umbral 70), aplica one-hot y reordena según `empleabilidad_features.joblib`. Cambiar `utils/tags.py` cambia las predicciones.

No son modelos entrenados:
- Recomendación de puestos: palabras clave contra `data/puestos_keywords.json` (278 puestos).
- Áreas de mejora: reglas `if`. Preguntas de entrevista: plantillas con `random` (el prompt que se construye solo se imprime).
- Extracción y matching: prompts a Claude, sin fine-tuning.

Evolución de la extracción: NER local de Hugging Face (`mrm8488/bert-spanish-cased-finetuned-ner`) + regex → el mismo NER por la Inference API → Claude, en la rama `change_from_hf_to_atnr`. El matching pasó de reglas con pesos a Claude en la misma rama. La versión anterior sigue en el historial de git.

Código sin uso: `models/cv_summarizer.py` (BART), `utils/job_categories.py`, `utils/standard_*.py` y, en el front, `components/data-review-modal.tsx`.

## Dónde quedamos (31/12/2026)

El modelo no se está entrenando: se entrenó offline el 30/12/2026 y la API solo lo usa. El feedback se recoge, pero **el reentrenamiento con feedback no está hecho**.

Siguientes pasos, en orden:
1. ~~Probar un guardado real desde "Registrar Feedback" en local.~~ Hecho el 31/12/2026 con una ficha ficticia, ya borrada: guarda, avisa si falla sin cerrar el modal y borra en cascada.
2. ~~Commit de los dos repos.~~ Subidos a `main` el 31/12/2026. Render (`2bd1186`) y Vercel (`3e2b914`) despliegan solos al subir a `main`; comprobado que sirven esas versiones. Render tarda unos 6 minutos.
3. **Siguiente.** Volver a evaluar a los candidatos con ESO, FP, Máster, Grado o Doctorado, o con "Perfil de Formación" relleno. Primero contar cuántos son y decírselo al usuario: sobrescribe sus scores en la base. Antes, comprobar que Render sirve la última versión (ver abajo).
4. ~~Corregir "Grado"/"Doctorado" y `trainingProfile`.~~ Decidido, aplicado y subido a `main` el 31/12/2026 (detalle en "Problemas conocidos").
5. Reentrenar con feedback (sin empezar). Falta:
   - Guardar con cada feedback una copia de los datos con los que se evaluó. Hoy solo se guarda el score; si la ficha se edita después (p. ej., `jobSeeker` pasa a "no" tras la contratación), se entrenaría con información posterior al resultado.
   - Un script que una `feedbacks` y `candidates` al dataset; `train_employability.py` solo lee el Excel.
   - Un criterio para elegir el resultado final si un candidato tiene varios feedbacks.
   - Casos suficientes. El usuario maneja 5.000 como referencia; no es un umbral medido. Con unos cientos ya se puede medir el acierto del modelo.

## Documento del TFM

"Del dato al modelo: cómo se entrenó la plataforma de inserción laboral" (Claude Docs, privado, creado el 31/12/2026): https://claude.ai/artifact/15b3gNtMvJQqdGVqRS3CaP. Cubre la cadena de valor del dato, el entrenamiento, los resultados, los límites y la ética. Si cambian el modelo o las métricas, actualizarlo.

## Problemas conocidos

Detectados leyendo y ejecutando el código; siguen sin corregir. Tenerlos en cuenta al documentar resultados. Los ya corregidos están al final de la sección.

Afectan al score:
- Los universitarios puntúan por debajo de ESO y FP con un perfil básico (0,45 frente a 0,55, no "apto"); con experiencia y skills, 0,53 frente a 0,56. Es lo que aprendió el modelo: en el dataset consiguió trabajo el 37 % de `licenciado` (n = 1.490) y el 42 % de `grado` (n = 11.217). Límite pendiente de explicar en el documento del TFM.
- "Grado en curso" sigue contando como `grado` por parecido; "FP en curso" ya no cuenta como título.
- Si falla la predicción, se devuelve 0,5 sin avisar al front.

Afectan a datos o funcionalidad:
- `/candidate-matcher` no consulta formación ni idiomas: Claude los recibe siempre vacíos.
- Las ofertas sin fecha de inicio o fin nunca entran en `/offer-matcher`.
- El feedback de contratación se guarda en `feedbacks`, pero el reentrenamiento no lo usa todavía.
- El `dockerfile` arranca `app.main:app`, pero el módulo es `main:app`.

Corregidos en el back el 30/12/2026:
- `*_Desconocido` nunca se activaba al servir: el modelo reentrenado ya no usa esas variables. Un perfil vacío pasa de 0,54 a 0,44 y deja de salir como "apto".
- `db/session.py` imprimía la URL de la base, con la clave, en los logs.

Corregidos el 31/12/2026 (subidos a `main` en los dos repos):
- Back: un candidato sin skills ya no provoca un 500; recibe una pregunta genérica.
- Back: `traducir_formacion` convierte ESO y FP en `grado` (así los aprendió el modelo) y Máster en `licenciado` (no está en el dataset). Solo al servir. Mismo perfil de prueba: ESO y FP pasan de 0,43 a 0,54; Máster, de 0,43 a 0,45. "Interesado en FP" o "sin terminar" no cuentan.
- Back: "Grado" universitario y "Doctorado" cuentan como `licenciado`, igual que Máster; Grado medio y superior siguen en `grado`. Se decidió así para que Grado no puntúe por encima de Máster y Licenciatura.
- Back: "Perfil de Formación" (`trainingProfile`) se suma a la formación del CV; antes la sustituía. ESO + "Interesado en formarse" pasa de 0,43 a 0,55.
- Para comprobar que Render sirve esta versión: `POST /process-candidate-data` con `{"id":"prueba","name":"Prueba","gender":"m","age":35,"birthCountry":"España","maritalStatus":"soltero","jobSeeker":true,"numLanguages":1,"education":[{"degree":"Grado","year":null}]}` → 0,45 (antes 0,55).
- Front: `sendFeedback` guarda en la tabla nueva `feedbacks` (`POST /api/candidates/[id]/feedback`) junto con el score vigente. Si falla, el modal no se cierra. Borrar un candidato borra su feedback.
- La tabla `feedbacks` ya está creada en Neon (31/12/2026, `npx prisma db push`) y el guardado está probado desde la interfaz en local.

Desplegado el 31/12/2026 en Render y Vercel con una base Neon nueva. Comprobado que Render sirve el modelo reentrenado (perfil casi vacío → 0,44). La clave de la base anterior sigue en el historial de git (commit `60bf952`): falta confirmar que esa base está borrada o con la clave rotada.

Pendiente (31/12/2026): el cuaderno descarga el dataset desde un enlace de Google Drive; comprobar que no esté compartido con «cualquiera con el enlace».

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
