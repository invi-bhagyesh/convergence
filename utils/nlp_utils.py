import tiktoken


def count_tokens(text: str, model_name: str = "gpt-4o-mini") -> int:
    """Count the number of tokens in a text."""
    encoding = tiktoken.encoding_for_model(model_name)
    return len(encoding.encode(text))
