"""
Token counting and cost estimation helpers.
Prices are per 1K tokens (USD).
"""

PRICING = {
    "gpt-5-mini": {"input": 0.00025, "output": 0.00200},
    "gpt-5":      {"input": 0.00125, "output": 0.01000},
    "default":    {"input": 0.00025, "output": 0.00200},
}


def count_tokens(text: str, model: str = "gpt-5-mini") -> int:
    """Estimate token count. Uses tiktoken if available, else approximates."""
    if not text:
        return 0

    try:
        import tiktoken
        try:
            encoding = tiktoken.encoding_for_model(model)
        except Exception:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception:
        # Rough fallback: ~1.3 tokens per word
        return max(1, int(len(text.split()) * 1.3))


def estimate_cost(input_tokens: int, output_tokens: int, model: str = "gpt-5-mini") -> dict:
    """Return input, output and total cost for given token counts."""
    prices = PRICING.get(model, PRICING["default"])

    input_cost = (input_tokens / 1000.0) * prices["input"]
    output_cost = (output_tokens / 1000.0) * prices["output"]
    total_cost = input_cost + output_cost

    return {
        "input_cost": round(input_cost, 6),
        "output_cost": round(output_cost, 6),
        "total_cost": round(total_cost, 6),
    }