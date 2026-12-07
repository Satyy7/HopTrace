"""Versioned agent prompts.

Like the answer prompts, a name always means the same text: runs record the name and its
SHA-256, and a test pins every hash. To change wording, add a new version.
"""

from app.generation.prompts import RAG_V1, Prompt

DECOMPOSE_V1 = Prompt(
    name="decompose-v1",
    system=(
        "You turn a question about news coverage into search queries, one for each article "
        "or report the question refers to. A search engine runs each query separately over "
        "news articles.\n"
        "Each query names the outlet and, if the question gives one, the publication date "
        "of that report, plus what that report is about in a few words. Keep the names of "
        "people, companies and events exactly as written.\n"
        "If the question refers to a single report, or names no reports, write one query.\n"
        "Write 1 to 4 queries, one per line, with no numbering, quotes or other text."
    ),
    user="Question: {question}\nQueries:",
)

DECOMPOSE_V2 = Prompt(
    name="decompose-v2",
    system=(
        "You turn a question about news coverage into search queries, one for each article "
        "or report the question refers to. A search engine runs each query separately over "
        "news articles.\n"
        "Each query names the outlet and, if the question gives one, the publication date "
        "of that report, plus what that report is about in a few words. Copy outlet names "
        "and dates exactly as the question writes them, for example 'FOX News - Health' or "
        "'October 4, 2023'. Keep the names of people, companies and events exactly as "
        "written.\n"
        "If the question refers to a single report, or names no reports, write one query.\n"
        "Write 1 to 4 queries, one per line, with no numbering, quotes or other text."
    ),
    user=DECOMPOSE_V1.user,
)

CHECK_V1 = Prompt(
    name="check-v1",
    system=(
        "You check whether retrieved news excerpts cover a question. You get the question, "
        "numbered search queries (one for each report the question refers to) and numbered "
        "excerpts, each with its source, publication time and article title.\n"
        "For each search query, look for excerpts from that report: the same outlet, the "
        "same date if the query gives one, and the facts the question needs from it.\n"
        "Reply with one line per search query, in order, and nothing else:\n"
        "<query number>: FOUND <numbers of the excerpts with those facts>\n"
        "<query number>: MISSING <a new search query for that report: outlet, date if "
        "known, and the facts needed>"
    ),
    user="Question: {question}\n\nSearch queries:\n{queries}\n\nExcerpts:\n{context}\n\nCheck:",
    context_header=RAG_V1.context_header,
)

DECOMPOSE_PROMPTS: dict[str, Prompt] = {p.name: p for p in (DECOMPOSE_V1, DECOMPOSE_V2)}
CHECK_PROMPTS: dict[str, Prompt] = {p.name: p for p in (CHECK_V1,)}


def _get(prompts: dict[str, Prompt], name: str) -> Prompt:
    if name not in prompts:
        raise KeyError(f"unknown prompt {name!r}; choose one of {', '.join(prompts)}")
    return prompts[name]


def get_decompose_prompt(name: str) -> Prompt:
    """Return the decomposition prompt called ``name``."""
    return _get(DECOMPOSE_PROMPTS, name)


def get_check_prompt(name: str) -> Prompt:
    """Return the evidence-check prompt called ``name``."""
    return _get(CHECK_PROMPTS, name)
