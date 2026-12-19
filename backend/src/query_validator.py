import tiktoken

MAX_QUERY_CHARS = 2_000
MAX_QUERY_TOKENS = 256


class QueryValidationError(ValueError):
    """The user can correct the question and retry."""


def validate_query(query: str) -> str:
    """Check the raw length before tokenizing the trimmed question for GPT-OSS."""
    if len(query) > MAX_QUERY_CHARS:
        raise QueryValidationError(
            f"Query cannot exceed {MAX_QUERY_CHARS} characters.")

    query = query.strip()
    if not query:
        raise QueryValidationError("Query cannot be empty.")

    encoding = tiktoken.get_encoding("o200k_harmony")
    token_count = len(encoding.encode_ordinary(query))
    if token_count > MAX_QUERY_TOKENS:
        raise QueryValidationError(
            f"Query contains {token_count} tokens. "
            f"Maximum allowed is {MAX_QUERY_TOKENS} tokens."
        )

    return query
