import argparse
import os
import json
import subprocess
from typing import Tuple, List, Dict

from openai import OpenAI


# --- configuration (can be overridden via environment variables) ---
QDRANT_URL = os.getenv("QDRANT_URL", "https://1496a69c-9ea2-4fca-aaf4-7f09f6cb2e71.us-west-2-0.aws.cloud.qdrant.io:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.JqO8TmilPc9S_SZiABjmZm3xNQH9FIY9EYaI_YIem9o")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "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")

JSON_DB = os.getenv("JSON_DB_PATH", "example-ui.json")


def prompt_if_missing(value: str, prompt: str) -> str:
    v = (value or "").strip()
    if v:
        return v
    return input(prompt).strip()


def upsert_json(
    term: str,
    tags: List[str],
    definition_by_tags: Dict[str, str],
    examples_by_tag: Dict[str, List[str]],
    json_path: str = JSON_DB,
    ko_term: str = None,
    en_term: str = None,
):
    items = []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            items = json.load(f) or []
    except FileNotFoundError:
        items = []

    # Merge into existing by any of term/en_term/ko_term
    idx = None
    tl = (term or "").strip().lower()
    enl = (en_term or "").strip().lower()
    kol = (ko_term or "").strip()
    for i, it in enumerate(items):
        it_term_l = (it.get("term") or "").strip().lower()
        it_en_l = (it.get("en_term") or "").strip().lower()
        it_ko = (it.get("ko_term") or "").strip()
        if it_term_l == tl or (enl and it_en_l == enl) or (kol and it_ko == kol):
            idx = i
            break

    if idx is None:
        items.append({
            "term": term,
            "ko_term": ko_term or "",
            "en_term": en_term or "",
            "tags": tags[:],
            "definition_by_tags": definition_by_tags.copy(),
            "examples_by_tag": {k: v[:] for k, v in examples_by_tag.items()},
        })
    else:
        it = items[idx]
        # set bilingual fields if missing or empty
        if ko_term and not (it.get("ko_term") or "").strip():
            it["ko_term"] = ko_term
        if en_term and not (it.get("en_term") or "").strip():
            it["en_term"] = en_term
        # update tags
        existing_tags = [str(x).strip() for x in (it.get("tags") or [])]
        merged_tags = list(dict.fromkeys(existing_tags + tags))  # dedupe, keep order
        it["tags"] = merged_tags
        # update definition_by_tags map
        defs_map = dict(it.get("definition_by_tags") or {})
        defs_map.update({k: v for k, v in definition_by_tags.items() if v is not None})
        it["definition_by_tags"] = defs_map
        # update examples_by_tag (no flat examples stored)
        by_tag = dict(it.get("examples_by_tag") or {})
        for k, v in examples_by_tag.items():
            by_tag[k] = v[:]  # replace with latest for that tag
        it["examples_by_tag"] = by_tag

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def run_make_embedding_for_term(term: str):
    subprocess.run(["python3", "make_embedding.py", "--term", term], check=False)


def term_exists_in_json(term: str, tag: str, json_path: str = JSON_DB, alt_terms: List[str] = None) -> bool:
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f) or []
    except FileNotFoundError:
        return False
    t = (term or "").strip().lower()
    alts = [(x or "").strip().lower() for x in (alt_terms or []) if str(x).strip()]
    g = (tag or "").strip().lower()
    for it in data:
        it_terms = {
            (it.get("term") or "").strip().lower(),
            (it.get("en_term") or "").strip().lower(),
            (it.get("ko_term") or "").strip().lower(),
        }
        if t in it_terms or any(alt in it_terms for alt in alts):
            # legacy single-tag entry
            legacy_tag = (it.get("tag") or "").strip().lower()
            if legacy_tag and legacy_tag == g:
                return True
            # new multi-tag entry
            tags_list = [str(x).strip().lower() for x in (it.get("tags") or [])]
            if g in tags_list:
                return True
    return False


def validate_term_with_llm(term: str, client: OpenAI) -> Tuple[bool, str]:
    prompt = (
        "Decide if the given string is a plausible UI/UX term or generally recognized word/phrase (Korean or English).\n"
        "Return JSON only with keys 'valid' (true/false) and 'reason'.\n"
        f"term: {term}\n"
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {"role": "system", "content": "You validate if a string is a real/plausible term/word and not gibberish."},
                {"role": "user", "content": prompt},
            ],
        )
        text = (resp.choices[0].message.content or "{}").strip()
        data = json.loads(text)
        return bool(data.get("valid", False)), str(data.get("reason", ""))
    except Exception as e:
        return False, f"validation_failed: {e}"


def generate_definition_and_examples_for_tag(term: str, tag: str, client: OpenAI, guidance: str = "") -> Tuple[str, List[str]]:
    prompt = (
        "For the given UI/UX term and a specific field/domain tag, write a clear single-sentence definition (if distinct)"
        " and two concise examples that are appropriate for that tag.\n"
        "Return JSON: {\"definition\": \"...\", \"examples\": [\"ex1\", \"ex2\"]}. If the definition is the same as general usage, you can repeat it.\n"
        "Use Korean. Each example must be one sentence.\n"
        f"term: {term}\n"
        f"tag: {tag}\n"
    )
    if guidance:
        prompt += f"Guidance: {guidance}\n"
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,
        messages=[
            {"role": "system", "content": "You write concise Korean definitions and exactly two examples per tag for UI/UX terms."},
            {"role": "user", "content": prompt},
        ],
    )
    text = (resp.choices[0].message.content or "{}").strip()
    try:
        js = json.loads(text)
        definition = str(js.get("definition", "")).strip()
        examples = [str(x).strip() for x in (js.get("examples") or [])][:2]
        # ensure exactly two examples (pad if needed)
        while len(examples) < 2:
            examples.append("")
        return definition, examples
    except Exception:
        return "", ["", ""]


def _contains_korean(text: str) -> bool:
    if not text:
        return False
    for ch in text:
        code = ord(ch)
        if 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F or 0xAC00 <= code <= 0xD7A3:
            return True
    return False


def translate_term(term: str, target_lang: str, client: OpenAI) -> str:
    """Translate a UI/UX term to target language ('en' or 'ko'). Return empty string on failure."""
    if not term:
        return ""
    target = "English" if target_lang == "en" else "Korean"
    prompt = (
        "Translate the following UI/UX term into " + target + ". Keep it as a concise term without explanations.\n"
        "Return JSON only: {\"term\": \"...\"}.\n"
        f"term: {term}\n"
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {"role": "system", "content": "You translate UI/UX terms between Korean and English and return strict JSON."},
                {"role": "user", "content": prompt},
            ],
        )
        text = (resp.choices[0].message.content or "{}").strip()
        data = json.loads(text)
        return str(data.get("term", "")).strip()
    except Exception:
        return ""


def validate_term_tag_relation(term: str, tag: str, client: OpenAI) -> Tuple[bool, str]:
    prompt = (
        "Given a term and a field/domain tag, decide if the term is commonly used in that field (i.e., the relation is appropriate).\n"
        "Output JSON only: {\"consistent\": true|false, \"reason\": \"...\"}.\n"
        f"term: {term}\n"
        f"tag: {tag}\n"
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {"role": "system", "content": "You verify if a term belongs to the specified field/domain and flag mismatches."},
                {"role": "user", "content": prompt},
            ],
        )
        text = (resp.choices[0].message.content or "{}").strip()
        data = json.loads(text)
        return bool(data.get("consistent", False)), str(data.get("reason", ""))
    except Exception as e:
        return False, f"relation_validation_failed: {e}"


def pick_tags_with_llm(term: str, tag_list: List[str], client: OpenAI) -> List[str]:
    """Pick 1-3 tags from tag_list appropriate for the term. Returns sorted unique list preserving provided order where possible."""
    list_str = ", ".join(tag_list)
    prompt = (
        "From the allowed tag list, choose 1 to 3 tags that best match the given term.\n"
        "Return JSON only: {\"tags\": [\"tag1\", \"tag2\", ...]}.\n"
        f"Allowed tags: [{list_str}]\n"
        f"term: {term}\n"
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {"role": "system", "content": "You select 1-3 tags strictly from the allowed list; no new tags."},
                {"role": "user", "content": prompt},
            ],
        )
        text = (resp.choices[0].message.content or "{}").strip()
        data = json.loads(text)
        picked = [str(x).strip() for x in (data.get("tags") or [])]
    except Exception:
        picked = []
    # sanitize: keep order as in tag_list, cap 3, dedupe
    allowed_set = {t.lower(): t for t in tag_list}
    seen = set()
    result: List[str] = []
    # Prefer LLM order but filter to allowed
    for t in picked:
        tl = t.lower()
        if tl in allowed_set and tl not in seen:
            seen.add(tl)
            result.append(allowed_set[tl])
            if len(result) >= 3:
                break
    # Fallback: if empty, default to first allowed tag
    if not result and tag_list:
        result = [tag_list[0]]
    return result


def main():
    ap = argparse.ArgumentParser(description="Add a new term to Qdrant collections (auto-generate definition and examples)")
    ap.add_argument("--term")
    args = ap.parse_args()

    term = prompt_if_missing(args.term, "Enter term: ")
    # Initialize client early (needed for tag selection)
    client = OpenAI(api_key=OPENAI_API_KEY)
    # Prepare bilingual fields
    if _contains_korean(term):
        ko_term = term
        en_term = translate_term(term, "en", client)
    else:
        en_term = term
        ko_term = translate_term(term, "ko", client)
    # Determine tags via LLM from allowed list (fixed test list)
    allowed_tags = ["frontend", "backend", "uxui", "design", "marketing", "datascience", "artificialintelligence", "business", "communication"]
    tags = pick_tags_with_llm(en_term or term, allowed_tags, client)
    if not term:
        print("No term")
        return
    if not tags:
        print("No tags")
        return

    # Validate term plausibility (abuse/gibberish guard)
    is_valid, valid_reason = validate_term_with_llm(term, client)
    if not is_valid:
        print("REJECTED")
        print("verdict:", "invalid_term")
        print("reason:", valid_reason)
        return

    # If term already exists with some tags, prevent exceeding 3 after merge
    try:
        with open(JSON_DB, "r", encoding="utf-8") as f:
            existing_items = json.load(f) or []
    except FileNotFoundError:
        existing_items = []
    # Find existing by any of term/en_term/ko_term
    term_l = term.strip().lower()
    en_l = (en_term or "").strip().lower()
    ko_s = (ko_term or "").strip()
    existing_item = None
    for it in existing_items:
        it_terms = {
            (it.get("term") or "").strip().lower(),
            (it.get("en_term") or "").strip().lower(),
            (it.get("ko_term") or "").strip(),
        }
        if term_l in it_terms or en_l in it_terms or ko_s in it_terms:
            existing_item = it
            break
    existing_tags = [str(x).strip() for x in (existing_item.get("tags") or [])] if existing_item else []
    proposed_merge = list(dict.fromkeys(existing_tags + tags))
    if len(proposed_merge) > 3:
        print("REJECTED")
        print("verdict:", "too_many_tags")
        print("reason:", "Adding these tags would exceed the maximum of 3 tags for a term.")
        return

    # Avoid duplicates for each (term, tag)
    for t in tags:
        if term_exists_in_json(term, t, JSON_DB, alt_terms=[en_term, ko_term]):
            print("REJECTED")
            print("verdict:", "duplicate_term_tag")
            print("reason:", f"The (term, tag) pair already exists: ({term}, {t}).")
            return

    # Check whether each (term, tag) semantically matches; keep only consistent tags
    consistent_tags: List[str] = []
    for t in tags:
        is_consistent, _ = validate_term_tag_relation(en_term or term, t, client)
        if is_consistent:
            consistent_tags.append(t)
    if not consistent_tags:
        print("REJECTED")
        print("verdict:", "no_related_tag")
        print("reason:", "The term does not relate to any allowed tag.")
        return
    tags = consistent_tags[:3]

    # Generate content with retries until assessment passes (or up to 3 attempts)
    definition_by_tags: Dict[str, str] = {}
    examples_by_tag: Dict[str, List[str]] = {}
    verdict, reason = "inaccurate", ""
    for attempt in range(3):
        definition_by_tags.clear()
        examples_by_tag.clear()
        guidance = "" if attempt == 0 else (
            "이전 결과가 정확하지 않습니다. 태그 맥락을 분명히 반영하고, 정의를 한 문장으로 간결하고 정확하게 작성하세요. "
            "예시는 태그 상황에 꼭 맞는 두 개의 한 문장 예시로 생성하세요. 사유: " + (reason or "정확도 부족")
        )
        for t in tags:
            base_term = en_term or term
            d, exs = generate_definition_and_examples_for_tag(base_term, t, client) if not guidance else generate_definition_and_examples_for_tag(base_term, t, client, guidance)
            definition_by_tags[t] = d
            exs = (exs or ["", ""])[:2]
            while len(exs) < 2:
                exs.append("")
            examples_by_tag[t] = exs

        # Assess using first tag as representative
        try:
            from assessment import assess_submission
            first_tag = tags[0]
            verdict, reason = assess_submission(term, (definition_by_tags.get(first_tag) or ""), (examples_by_tag.get(first_tag) or [""])[0], OPENAI_API_KEY)
        except Exception as e:
            verdict, reason = "inaccurate", f"assessment_failed: {e}"

        if verdict in ("mostly_accurate", "accurate") and (definition_by_tags.get(first_tag) or "").strip():
            break

    if verdict not in ("mostly_accurate", "accurate"):
        print("REJECTED")
        print("verdict:", verdict)
        print("reason:", reason)
        return

    # Persist and index
    upsert_json(term, tags, definition_by_tags, examples_by_tag, JSON_DB, ko_term=ko_term, en_term=en_term)
    run_make_embedding_for_term(term)

    print("OK")
    print("verdict:", verdict)
    print("reason:", reason)


if __name__ == "__main__":
    main()


