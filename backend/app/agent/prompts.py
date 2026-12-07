"""Versioned agent prompts.

Like the answer prompts, a name always means the same text: runs record the name and its
SHA-256, and a test pins every hash. To change wording, add a new version.
"""

from app.generation.prompts import Prompt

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

DECOMPOSE_PROMPTS: dict[str, Prompt] = {p.name: p for p in (DECOMPOSE_V1, DECOMPOSE_V2)}


def get_decompose_prompt(name: str) -> Prompt:
    """Return the decomposition prompt called ``name``."""
    if name not in DECOMPOSE_PROMPTS:
        raise KeyError(f"unknown prompt {name!r}; choose one of {', '.join(DECOMPOSE_PROMPTS)}")
    return DECOMPOSE_PROMPTS[name]
