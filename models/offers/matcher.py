from typing import List, Dict
from schemas.cv import ExtractedCVData
from sqlalchemy.ext.asyncio import AsyncSession
from models.offers.loader import load_offers
from anthropic import AsyncAnthropic
import json

client = AsyncAnthropic()

async def match_offers(
    candidate_data: ExtractedCVData,
    recommended_positions: List[str],
    db: AsyncSession | None = None
) -> List[Dict]:

    offers = await load_offers(db)
    if not offers:
        return []

    # Preparar datos para Claude
    candidate_profile = {
        "skills": candidate_data.skills,
        "experience": [{"title": e.title, "years": e.years} for e in candidate_data.experience],
        "education": [{"degree": e.degree} for e in candidate_data.education],
        "languages": [{"name": l.name, "level": l.level} for l in candidate_data.languages],
    }

    offers_list = [
        {
            "id": o.id if not isinstance(o, dict) else o["id"],
            "puesto": o.puesto if not isinstance(o, dict) else o["puesto"],
            "empresa": o.empresa if not isinstance(o, dict) else o["empresa"],
            "categoria": o.categoria if not isinstance(o, dict) else o["categoria"],
            "descripcion": o.descripcion if not isinstance(o, dict) else o.get("descripcion", ""),
        }
        for o in offers
    ]

    prompt = f"""Eres un sistema de matching laboral. Dado el perfil de un candidato y una lista de ofertas de trabajo, evalúa qué tan compatible es el candidato con cada oferta.

Perfil del candidato:
{json.dumps(candidate_profile, ensure_ascii=False, indent=2)}

Ofertas disponibles:
{json.dumps(offers_list, ensure_ascii=False, indent=2)}

Devuelve SOLO un JSON con esta estructura, sin texto adicional:
{{
  "matches": [
    {{
      "offer_id": "uuid-del-offer",
      "puesto": "nombre del puesto",
      "empresa": "nombre empresa",
      "score": 75,
      "reasons": ["razón 1", "razón 2"]
    }}
  ]
}}

Reglas:
- score es un número entre 0 y 100
- Solo incluye ofertas con score > 20
- reasons son 1-3 frases cortas explicando el match
- Ordena por score descendente
- Sé semántico: "mozo de almacén" y "operario de almacén" son similares"""

    message = await client.messages.create(
        model="claude-haiku-4-5-20251001",  # haiku es suficiente y más rápido
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )

    raw = message.content[0].text.strip()
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    data = json.loads(raw.strip())

    return [
        {
            "offer_id": m["offer_id"],
            "puesto": m["puesto"],
            "empresa": m["empresa"],
            "score": m["score"],
            "reasons": m["reasons"],
        }
        for m in data.get("matches", [])
    ]