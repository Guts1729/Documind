"""Recognize study questions without inventing answers or changing the embedding model."""
import re


def study_term(query: str) -> str | None:
    text = re.sub(r"\s+", " ", query).strip().strip("?.! \"'“”")
    prefixes = (
        r"what\s+(?:is|are)\s+(?:meant\s+by\s+)?",
        r"what\s+does\s+(.+?)\s+(?:mean|stand\s+for)$",
        r"(?:please\s+)?(?:define|explain|describe)\s+(?:the\s+term\s+)?",
        r"(?:the\s+)?(?:meaning|definition|expansion)\s+of\s+",
    )
    term = None
    for prefix in prefixes:
        match = re.match(prefix, text, re.I)
        if match:
            term = match.group(1) if match.lastindex else text[match.end():]
            break
    if term is None:
        words = text.split()
        if not 1 <= len(words) <= 4 or re.search(r"\b(how|why|when|where|who|which|compare|difference|versus|vs|and)\b", text, re.I):
            return None
        term = text
    term = re.split(r"\s+(?:in|for|with|and|using)\s+|,", term, maxsplit=1, flags=re.I)[0]
    term = re.sub(r"^(?:a|an|the)\s+", "", term, flags=re.I)
    term = re.sub(r"\s+(?:mean|means|meaning|definition)$", "", term, flags=re.I).strip(" ?.!\"'“”")
    return term if 0 < len(term.split()) <= 7 else None


def term_pattern(term: str) -> str:
    # Singular/plural variants only: broad stemming merges unrelated scientific terms.
    words = term.split()
    last = words[-1]
    if last.islower() and len(last) > 3 and last.endswith('s') and not last.endswith(('ss', 'is', 'us')):
        last = last[:-1]
    ending = re.escape(last) + (r"s?" if last.islower() and not last.endswith('s') else '')
    return r"\b" + r"\s+".join([*(re.escape(word) for word in words[:-1]), ending]) + r"\b"


def definition_patterns(query: str) -> list[re.Pattern]:
    term = study_term(query)
    if not term:
        return []
    target = term_pattern(term)
    patterns = [
        re.compile(target + r"\s*(?:\([^)]{1,100}\)\s*)?(?:(?:is|are)\s+(?!(?:not|used|shown|discussed|evaluated|compared|listed|mentioned|presented|tested)\b)(?:(?:defined|known|described)\s+as\s+)?|refers?\s+to\s+|means?\s+|denotes?\s+|stands?\s+for\s+|estimates?\s+|measures?\s+|represents?\s+|[:—–]\s*)\S", re.I),
        re.compile(r"\b(?:called|known\s+as|termed)\s+(?:an?\s+)?" + target, re.I),
        re.compile(r"^" + target + r"\s+(?:An?|The|It|This)\s+\w", re.I),
    ]
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9]{1,9}", term):
        acronym = term.upper()
        expansion = r"[\w/-]*\s+".join(re.escape(char) for char in acronym) + r"[\w/-]*"
        patterns.append(re.compile(rf"\b{expansion}\s*\(\s*{re.escape(acronym)}\s*\)", re.I))
    return patterns


def evidence_sentences(text: str) -> list[str]:
    # PDF visual line breaks are not sentence boundaries. Keep the whole definition.
    flat = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    flat = re.sub(r"\s+", " ", flat).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\d\"“(])", flat)
    return [part.strip() for part in parts if part.strip()]
