import os
import json
import logging
import pdfplumber
from docx import Document
from anthropic import AsyncAnthropic
from schemas.cv import ExtractedCVData, ExperienceItem, EducationItem, LanguageItem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

client = AsyncAnthropic()  # toma ANTHROPIC_API_KEY del entorno automáticamente


async def extract_text_from_file(file_path: str) -> str:
    """Extrae texto crudo de PDF, DOCX o TXT."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        try:
            with pdfplumber.open(file_path) as pdf:
                return "".join(page.extract_text() or "" for page in pdf.pages)
        except Exception as e:
            logger.error(f"Error leyendo PDF: {e}")
            raise ValueError("No se pudo extraer texto del PDF.")

    elif ext == ".docx":
        try:
            doc = Document(file_path)
            return "\n".join(p.text for p in doc.paragraphs)
        except Exception as e:
            logger.error(f"Error leyendo DOCX: {e}")
            raise ValueError("No se pudo extraer texto del DOCX.")

    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    raise ValueError(f"Formato no soportado: {ext}")


async def extract_cv_data_from_text(
    raw_text: str, file_id: str, file_name: str
) -> ExtractedCVData:
    """Usa Claude para parsear el CV y devolver datos estructurados."""

    prompt = f"""Eres un extractor de datos de CVs en español. Analiza el siguiente CV y devuelve SOLO un JSON válido, sin texto adicional, sin bloques de código.

Estructura exacta:
{{
  "name": "nombre completo o null",
  "email": "email o null",
  "phone": "teléfono o null",
  "summary": "resumen profesional breve o null",
  "skills": ["habilidad1", "habilidad2"],
  "experience": [
    {{
      "title": "cargo o puesto",
      "company": "empresa o null",
      "years": 2
    }}
  ],
  "education": [
    {{
      "degree": "nivel (Primaria/ESO/Bachillerato/FP/Grado/Máster/Doctorado)",
      "institution": "nombre del centro o null", 
      "year": 2018
    }}
  ],
  "languages": [
    {{
      "name": "Español",
      "level": "Nativo"
    }}
  ]
}}

Reglas:
- "years" debe ser un número entero, si no hay fecha exacta estima por contexto
- Si un campo no aparece en el CV devuelve null o lista vacía según corresponda
- Devuelve SOLO el JSON, nada más

CV:
{raw_text}"""

    logger.info(f"Enviando CV a Claude para parseo (id: {file_id})")

    message = await client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )

    raw_json = message.content[0].text.strip()
    logger.info("Respuesta recibida de Claude")

    # por si acaso Claude añade ```json a pesar de las instrucciones
    if "```" in raw_json:
        raw_json = raw_json.split("```")[1]
        if raw_json.startswith("json"):
            raw_json = raw_json[4:]
        raw_json = raw_json.strip()

    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as e:
        logger.error(f"Error parseando JSON de Claude: {e}\nRespuesta: {raw_json}")
        raise ValueError("Claude devolvió una respuesta no válida.")

    return ExtractedCVData(
        name=data.get("name"),
        email=data.get("email"),
        phone=data.get("phone"),
        summary=data.get("summary"),
        skills=data.get("skills", []),
        experience=[
            ExperienceItem(
                title=e.get("title", ""),
                company=e.get("company"),
                years=int(e.get("years") or 0),
            )
            for e in data.get("experience", [])
        ],
        education=[
            EducationItem(
                degree=e.get("degree", ""),
                institution=e.get("institution"),
                year=e.get("year"),
            )
            for e in data.get("education", [])
        ],
        languages=[
            LanguageItem(
                name=l.get("name", ""),
                level=l.get("level", ""),
            )
            for l in data.get("languages", [])
        ],
        raw_text=raw_text,
    )