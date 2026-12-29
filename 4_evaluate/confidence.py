"""Confidence score — mean softmax probability of chosen tokens.

Used to verify calibration: mean confidence should track accuracy/BLEU.
"""

import statistics


def mean_confidence(probs):
    """Average softmax probability × 100 → percentage.

    probs : list of floats (probability of the chosen token at each step)
    """
    if not probs:
        return 0.0
    return round(statistics.mean(probs) * 100.0, 2)


def calibration_summary(confidences, bleus):
    """Return {mean_conf, mean_bleu} — for plotting confidence vs. BLEU."""
    if not confidences:
        return {"mean_conf": 0.0, "mean_bleu": 0.0}
    return {
        "mean_conf": round(statistics.mean(confidences), 1),
        "mean_bleu": round(statistics.mean(bleus), 2),
    }


if __name__ == "__main__":
    probs = [0.91, 0.88, 0.79, 0.85, 0.91]
    print("mean conf:", mean_confidence(probs))
    print(calibration_summary([26.2, 27.1, 32.3], [2.35, 1.19, 3.88]))
