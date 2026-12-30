"""Validation guardrail — basic checks on translation results."""


def validate_result(result):
    """Check that result dictionary has required keys."""
    if not isinstance(result, dict):
        return False, "Result is not a dictionary"

    required = ("text", "confidence", "source")
    for key in required:
        if key not in result:
            return False, f"Missing key: {key}"

    if not result["text"]:
        return False, "Empty translation text"

    return True, "OK"
