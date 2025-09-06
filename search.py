import argparse
import json
import os
import difflib
from types import SimpleNamespace

from openai import OpenAI
from qdrant_client import QdrantClient


# --- config (env overrides allowed) ---
QDRANT_URL = os.getenv("QDRANT_URL", "https://1496a69c-9ea2-4fca-aaf4-7f09f6cb2e71.us-west-2-0.aws.cloud.qdrant.io:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.JqO8TmilPc9S_SZiABjmZm3xNQH9FIY9EYaI_YIem9o")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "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")
DEFAULT_COLLECTION = os.getenv("COLLECTION_NAME", "example_embeddings")


def load_glossary(json_path: str = "example-ui.json"):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            items = json.load(f)
    except Exception:
        return {}

    def _derive_definition(item):
        d = (item.get("definition") or "").strip()
        if d:
            return d
        dbt = item.get("definition_by_tags") or {}
        for _, val in (dbt.items() if isinstance(dbt, dict) else []):
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None

    def _derive_examples(item):
        ex = item.get("examples")
        if isinstance(ex, list) and ex:
            return ex
        ebt = item.get("examples_by_tag") or {}
        if isinstance(ebt, dict) and ebt:
            # pick first tag's examples
            for _, lst in ebt.items():
                if isinstance(lst, list) and lst:
                    return lst
        return None

    term_map = {}
    for it in items:
        definition = _derive_definition(it)
        examples = _derive_examples(it)
        definition_by_tags = it.get("definition_by_tags") or {}
        examples_by_tag = it.get("examples_by_tag") or {}
        tags = it.get("tags") or []
        ko_term = (it.get("ko_term") or "").strip()
        en_term = (it.get("en_term") or "").strip()
        base_term = (it.get("term") or "").strip()
        keys = []
        for k in (base_term, ko_term, en_term):
            ks = (k or "").strip()
            if ks:
                keys.append(ks)
        for k in keys:
            term_map[k] = {
                "term": base_term,
                "ko_term": ko_term,
                "en_term": en_term,
                "tags": tags,
                "definition": definition,
                "examples": examples,
                "definition_by_tags": definition_by_tags,
                "examples_by_tag": examples_by_tag,
            }
    return term_map


def _contains_korean(text: str) -> bool:
    if not text:
        return False
    for ch in text:
        o = ord(ch)
        if 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F or 0xAC00 <= o <= 0xD7A3:
            return True
    return False


def _extract_choseong(text: str) -> str:
    CHOSEONG = [
        "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ",
        "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
    ]
    result = []
    for ch in (text or ""):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            base = code - 0xAC00
            ci = base // 588  # 21*28
            result.append(CHOSEONG[ci])
        else:
            # Skip non-Hangul syllables for choseong comparison
            continue
    return "".join(result)


def _normalize_for_match(text: str) -> str:
    t = (text or "").lower().strip()
    # Remove all whitespace to make Hangul matching more tolerant to spacing typos
    return "".join(ch for ch in t if not ch.isspace())


def _fuzzy_score_term(a: str, b: str) -> float:
    """Return a similarity score tolerant to minor typos and spacing differences.

    Uses SequenceMatcher on both raw and whitespace-stripped forms and returns the max.
    """
    a0 = (a or "")
    b0 = (b or "")
    a1 = a0.lower()
    b1 = b0.lower()
    s_raw = difflib.SequenceMatcher(None, a1, b1).ratio()
    na = _normalize_for_match(a0)
    nb = _normalize_for_match(b0)
    s_nowhite = difflib.SequenceMatcher(None, na, nb).ratio()
    # Choseong-based ratio for Hangul syllables
    ca = _extract_choseong(a0)
    cb = _extract_choseong(b0)
    s_choseong = difflib.SequenceMatcher(None, ca, cb).ratio() if (ca and cb) else 0.0
    s = max(s_raw, s_nowhite, s_choseong)
    # Light boost if one contains the other after normalization
    if na and nb and (na in nb or nb in na):
        s = min(1.0, s + 0.1)
    if ca and cb and (ca in cb or cb in ca):
        s = min(1.0, s + 0.1)
    return s


def embed_query(openai_client: OpenAI, text: str):
    resp = openai_client.embeddings.create(input=text, model="text-embedding-3-small")
    return resp.data[0].embedding


def _translate_ko_to_en(client: OpenAI, text: str) -> str:
    try:
        prompt = (
            "Translate the following Korean term or phrase to concise English, returning ONLY the translation.\n" \
            + (text or "")
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {"role": "system", "content": "You translate Korean to concise English terms."},
                {"role": "user", "content": prompt},
            ],
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception:
        return text or ""


def search_qdrant(client: QdrantClient, collection: str, vector, k: int):
    try:
        hits = client.search(
            collection_name=collection,
            query_vector=vector,
            limit=max(k, 1),
            with_payload=True,
        )
        return hits or []
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--min_k", type=int, default=2)
    ap.add_argument("--max_k", type=int, default=5)
    ap.add_argument("--top_p", type=float, default=0.70)
    ap.add_argument("--dominance", type=float, default=0.60)
    ap.add_argument("--mode", help="Search mode: 'term' or 'free' (free text)")
    ap.add_argument("--collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--json", default="example-ui.json")
    ap.add_argument("--min_score", type=float, default=0.30)
    args = ap.parse_args()

    # Ask user for search mode first (term vs free text)
    raw_mode = (args.mode or input("Search mode (term/free): ").strip()).lower()
    if raw_mode in ("term", "t"):
        query_mode = "term"
    elif raw_mode in ("free", "f", "free text", "text"):
        query_mode = "free"
    else:
        # one more try; default to free on invalid
        raw_mode = input("Please type 'term' or 'free': ").strip().lower()
        query_mode = "term" if raw_mode in ("term", "t") else "free"

    query = args.query or input("Enter a query: ").strip()
    if not query:
        print("No query")
        return

    glossary = load_glossary(args.json)
    glossary_terms_lower = {t.lower() for t in glossary.keys()}
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30.0)

    # Determine language of input (simple heuristic)
    input_lang = "ko" if _contains_korean(query) else "en"
    print("input_lang:", input_lang)

    # Determine request size (backward compat: --topk acts as max_k if provided)
    request_k = max(2, min(5, args.max_k or args.topk))
    term_scored = []
    if query_mode == "term":
        # Fuzzy match over ko_term or en_term based on input language (no embeddings)
        try:
            with open(args.json, "r", encoding="utf-8") as f:
                raw_items = json.load(f) or []
        except Exception:
            raw_items = []

        use_korean = _contains_korean(query)
        candidates = []
        for it in raw_items:
            if use_korean:
                cand = (it.get("ko_term") or "").strip() or (it.get("term") or "").strip()
            else:
                cand = (it.get("en_term") or "").strip() or (it.get("term") or "").strip()
            if cand:
                candidates.append(cand)

        ql = query.strip()
        scored = []
        for t in candidates:
            tl = (t or "")
            if not tl.strip():
                continue
            sim = _fuzzy_score_term(ql, tl)
            scored.append((t, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        # If Korean and top score weak, translate and fallback to English match
        if use_korean and (not scored or (scored[0][1] < 0.35)):
            en_query = _translate_ko_to_en(openai_client, ql)
            en_candidates = []
            for it in raw_items:
                cand = (it.get("en_term") or "").strip() or (it.get("term") or "").strip()
                if cand:
                    en_candidates.append(cand)
            en_scored = []
            for t in en_candidates:
                if not (t or "").strip():
                    continue
                sim = _fuzzy_score_term(en_query, t)
                en_scored.append((t, sim))
            en_scored.sort(key=lambda x: x[1], reverse=True)
            if en_scored and (not scored or en_scored[0][1] >= scored[0][1]):
                scored = en_scored
        top = scored[:request_k]
        hits = [SimpleNamespace(payload={"term": t}, score=s) for (t, s) in top]
        term_scored = scored
    else:
        # Free-text: dual-collection search (definitions + examples) with bilingual fallback
        # and re-ranking by combined embedding + text similarity against concatenated content.
        query_vectors = [embed_query(openai_client, query)]
        if _contains_korean(query):
            try:
                q_en = _translate_ko_to_en(openai_client, query)
                if q_en and q_en.strip():
                    query_vectors.append(embed_query(openai_client, q_en))
            except Exception:
                pass

        candidate_to_emb_score = {}
        for qv in query_vectors:
            for coll in ("definition_embeddings", "example_embeddings"):
                tmp_hits = search_qdrant(qdrant_client, coll, qv, 12)
                for h in tmp_hits or []:
                    p = h.payload or {}
                    t = p.get("term")
                    if not t:
                        continue
                    s = max((getattr(h, "score", 0.0) or 0.0), 0.0)
                    prev = candidate_to_emb_score.get(t, 0.0)
                    if s > prev:
                        candidate_to_emb_score[t] = s

        # Build concatenated text per term for text similarity
        def build_text(enrich: dict) -> str:
            if not enrich:
                return ""
            parts = []
            dbt = enrich.get("definition_by_tags") or {}
            if isinstance(dbt, dict):
                for _, df in dbt.items():
                    if isinstance(df, str) and df.strip():
                        parts.append(df.strip())
            else:
                d = enrich.get("definition")
                if isinstance(d, str) and d.strip():
                    parts.append(d.strip())
            ebt = enrich.get("examples_by_tag") or {}
            if isinstance(ebt, dict):
                for _, lst in ebt.items():
                    if isinstance(lst, list):
                        for ex in lst[:3]:
                            if isinstance(ex, str) and ex.strip():
                                parts.append(ex.strip())
            else:
                exs = enrich.get("examples")
                if isinstance(exs, list):
                    for ex in exs[:3]:
                        if isinstance(ex, str) and ex.strip():
                            parts.append(ex.strip())
            return " \n".join(parts)

        # Re-rank by combined score
        combined = []
        for term_key, emb_score in candidate_to_emb_score.items():
            enrich = glossary.get(term_key or "", {})
            text_blob = build_text(enrich)
            txt_score = _fuzzy_score_term(query, text_blob)
            final = 0.6 * emb_score + 0.4 * txt_score
            combined.append((term_key, final))
        combined.sort(key=lambda x: x[1], reverse=True)
        combined = combined[:3]
        hits = [SimpleNamespace(payload={"term": t}, score=s) for (t, s) in combined]
        # Show exactly three if available
        args.min_k = min(3, max(1, len(hits)))
        args.max_k = min(3, max(1, len(hits)))
    if not hits:
        print("No result")
        print("Category:", 1)
        return
    # If best similarity is below threshold, treat as no result
    effective_min = args.min_score
    if query_mode == "term":
        # Be more tolerant for Korean fuzzy matches
        effective_min = 0.15 if input_lang == "ko" else 0.20
    elif query_mode == "free":
        # Allow lower threshold for exploratory free-text
        effective_min = min(effective_min, 0.15)
    if getattr(hits[0], "score", None) is None or hits[0].score < effective_min:
        print("No result")
        print("Category:", 1)
        return

    # If term mode: show only the best fuzzy match and immediate similars, then exit
    if query_mode == "term":
        best_term = hits[0].payload.get("term")
        best_score = max((getattr(hits[0], "score", 0.0) or 0.0), 0.0)
        print("\n✅ top result:")
        print(f"[1] term:", best_term, f"(possibility: {best_score*100:.1f}%)")
        enrich = glossary.get(best_term or "", {})
        if enrich:
            # show both language forms
            print("    ko_term:", enrich.get("ko_term"))
            print("    en_term:", enrich.get("en_term"))
            # show all definitions and examples
            dbt = enrich.get("definition_by_tags") or {}
            ebt = enrich.get("examples_by_tag") or {}
            if dbt:
                print("    definitions_by_tag:")
                for tg, df in dbt.items():
                    print("      -", tg + ":", df)
            else:
                print("    definition:", enrich.get("definition"))
            if ebt:
                print("    examples_by_tag:")
                for tg, lst in ebt.items():
                    print("      -", tg + ":")
                    for i, ex in enumerate(lst, 1):
                        print("         ", f"{i}.", ex)
            else:
                print("    examples:", enrich.get("examples"))
        else:
            print("    definition:", None)
            print("    examples:", None)
        print("Category:", 2)
        return

    # Adaptive nucleus-style selection: choose between min_k and max_k by cumulative score mass
    min_k = max(1, min(5, args.min_k))
    max_k = max(min_k, min(5, request_k))
    scores = [max((getattr(h, "score", 0.0) or 0.0), 0.0) for h in hits]
    total = sum(scores) or 1.0
    # Short-circuit: if the top hit dominates the mass, keep it minimal
    if scores and (scores[0] / total) >= max(0.0, min(1.0, args.dominance)):
        chosen_k = min_k
    else:
        cumulative = 0.0
        chosen_k = 0
        for i, s in enumerate(scores, 1):
            cumulative += s
            if i < min_k:
                continue
            chosen_k = i
            if cumulative / total >= max(0.0, min(1.0, args.top_p)):
                break
    if chosen_k == 0:
        chosen_k = min_k
    chosen_k = max(min_k, min(max_k, chosen_k, len(hits)))
    hits = hits[:chosen_k]

    # Rank by score (desc) and compute normalized probabilities
    ranked = [(h, max((getattr(h, "score", 0.0) or 0.0), 0.0)) for h in hits]
    ranked.sort(key=lambda x: x[1], reverse=True)
    scores = [s for _, s in ranked]
    ssum = sum(scores)
    if ssum <= 0:
        probs = [1.0 / len(scores)] * len(scores) if scores else []
    else:
        probs = [s / ssum for s in scores]
    hits = [h for h, _ in ranked]

    print("\n✅ top results:")
    for i, (h, p) in enumerate(zip(hits, probs), 1):
        payload = h.payload or {}
        term = payload.get("term")
        enrich = glossary.get(term or "", {})
        print(f"[{i}] term:", term, f"(possibility: {p*100:.1f}%)")
        if enrich:
            print("    ko_term:", enrich.get("ko_term"))
            print("    en_term:", enrich.get("en_term"))
            dbt = enrich.get("definition_by_tags") or {}
            ebt = enrich.get("examples_by_tag") or {}
            if dbt:
                print("    definitions_by_tag:")
                for tg, df in dbt.items():
                    print("      -", tg + ":", df)
            else:
                print("    definition:", enrich.get("definition"))
            if ebt:
                print("    examples_by_tag:")
                for tg, lst in ebt.items():
                    print("      -", tg + ":")
                    for j, ex in enumerate(lst, 1):
                        print("         ", f"{j}.", ex)
            else:
                print("    examples:", enrich.get("examples"))
        else:
            print("    definition:", None)
            print("    examples:", None)
        print()

    # Classify into four categories and print category index
    # category 1 already printed for 'No result'
    # 2: user selected term mode
    # 3: free text with at least one candidate >= 15%
    # 4: free text and no candidate >= 15%
    has_confident = any((p or 0.0) >= 0.15 for p in probs)
    if query_mode == "term":
        category_idx = 2
    else:
        category_idx = 3 if has_confident else 4
    print("Category:", category_idx)

    # Let user choose a result by index
    try:
        selection = input(f"Select 1..{len(hits)} (or press Enter to cancel): ").strip()
        if not selection:
            return
        idx = int(selection)
        if idx < 1 or idx > len(hits):
            print("Invalid selection")
            return
    except Exception:
        print("Invalid selection")
        return

    chosen = hits[idx - 1]
    chosen_payload = chosen.payload or {}
    chosen_term = chosen_payload.get("term")
    chosen_enrich = glossary.get(chosen_term or "", {})
    print("\n👉 You selected:")
    print("term:", chosen_term)
    if chosen_enrich:
        print("ko_term:", chosen_enrich.get("ko_term"))
        print("en_term:", chosen_enrich.get("en_term"))
        dbt = chosen_enrich.get("definition_by_tags") or {}
        ebt = chosen_enrich.get("examples_by_tag") or {}
        if dbt:
            print("definitions_by_tag:")
            for tg, df in dbt.items():
                print("  -", tg + ":", df)
        else:
            print("definition:", chosen_enrich.get("definition"))
        if ebt:
            print("examples_by_tag:")
            for tg, lst in ebt.items():
                print("  -", tg + ":")
                for k, ex in enumerate(lst, 1):
                    print("     ", f"{k}.", ex)
        else:
            print("examples:", chosen_enrich.get("examples"))
    else:
        print("definition:", chosen_payload.get("definition"))
        print("examples:", chosen_payload.get("examples"))

    # End of flow; no similar-terms suggestions


if __name__ == "__main__":
    main()