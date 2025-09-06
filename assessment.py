import os
import re
from typing import Tuple

from openai import OpenAI


ALLOWED_VERDICTS = {"inaccurate", "mostly_inaccurate", "half_accurate", "mostly_accurate", "accurate"}


SYSTEM_PROMPT = (
    "You are an expert curator. Given a UI/UX term with its definition and example,"
    " assess how accurate and appropriate the definition and example are for the term."
    " Consider: correctness, clarity, and whether the example truly illustrates the term."
    " Output strictly in JSON with keys 'verdict' and 'reason'. Use one of these verdicts only:"
    " 'inaccurate', 'mostly inaccurate', 'half accurate', 'mostly accurate', 'accurate'."
    " Keep reason to one sentence."
)


def assess_submission(term: str, definition: str, example: str, openai_api_key: str = None) -> Tuple[str, str]:
    """Returns (verdict, reason). Verdict normalized to one of:
    inaccurate | mostly_inaccurate | half_accurate | mostly_accurate | accurate
    """
    api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key) if api_key else OpenAI()

    user_content = {
        "term": term or "",
        "definition": definition or "",
        "example": example or "",
    }

    prompt = (
        "Assess this submission:\n"
        f"term: {user_content['term']}\n"
        f"definition: {user_content['definition']}\n"
        f"example: {user_content['example']}\n\n"
        "Return JSON only."
    )

    # Use chat completions
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )

    text = (resp.choices[0].message.content or "{}") if resp and resp.choices else "{}"
    verdict_raw, reason = _parse_json(text)
    verdict_norm = _normalize_verdict(verdict_raw)
    verdict_final = verdict_norm if verdict_norm in ALLOWED_VERDICTS else "inaccurate"
    return verdict_final, reason or ""


def _parse_json(text: str) -> Tuple[str, str]:
    import json
    try:
        data = json.loads(text)
        return str(data.get("verdict", "")), str(data.get("reason", ""))
    except Exception:
        return "inaccurate", "Could not parse assessment"


def _normalize_verdict(label: str) -> str:
    s = (label or "").strip().lower()
    # replace spaces and hyphens with underscores, drop other non-alphanumerics except underscore
    s = re.sub(r"[\s-]+", "_", s)
    s = re.sub(r"[^a-z_]", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


