from anthropic import AsyncAnthropic
from typing import List, Dict
import json

client = AsyncAnthropic()

async def match_candidates_from_offer(
    offer: Dict,
    candidates: List[Dict],
    limit: int = 10
) -> List[Dict]:

    if not candidates:
        return []

    offer_info = {
        "puesto": offer.get("puesto", ""),
        "categoria": offer.get("categoria", ""),
        "descripcion": offer.get("descripcion", ""),
    }

    candidates_list = [
        {
            "id": c["id"],
            "name": c["name"],
            "skills": c.get("skills", []),
            "experience": [
                {"title": e.get("title", ""), "years": e.get("years", 0)}
                for e in c.get("experience", [])
            ],
            "education": [
                {"degree": e.get("degree", "")}
                for e in c.get("education", [])
            ],
            "languages": [
                {"name": l.get("name", ""), "level": l.get("level", "")}
                for l in c.get("languages", [])
            ],
        }
        for c in candidates
    ]

    prompt = f"""Eres un sistema de matching laboral. Dada una oferta de trabajo y una lista de candidatos, evalúa qué tan compatible es cada candidato con la oferta.

Oferta:
{json.dumps(offer_info, ensure_ascii=False, indent=2)}

Candidatos:
{json.dumps(candidates_list, ensure_ascii=False, indent=2)}

Devuelve SOLO un JSON con esta estructura, sin texto adicional:
{{
  "matches": [
    {{
      "id": "id_del_candidato",
      "score": 75,
      "reasons": ["razón 1", "razón 2"]
    }}
  ]
}}

Reglas:
- score es un número entre 0 y 100
- Solo incluye candidatos con score > 20
- reasons son 1-3 frases cortas explicando el match
- Ordena por score descendente
- Sé semántico: evalúa experiencia relevante aunque el título no sea exacto"""

    message = await client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )

    raw = message.content[0].text.strip()
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    data = json.loads(raw.strip())

    # Enriquecer con datos del candidato original
    candidates_by_id = {str(c["id"]): c for c in candidates}

    results = []
    for m in data.get("matches", []):
        candidate_id = str(m["id"])
        c = candidates_by_id.get(candidate_id)
        if not c:
            continue
        results.append({
            "id": c["id"],
            "name": c["name"],
            "email": c.get("email"),
            "phone": c.get("phone"),
            "current_position": (
                c["experience"][0]["title"] if c.get("experience") else None
            ),
            "match_percentage": m["score"],
            "reasons": m["reasons"],
        })

    return results[:limit]