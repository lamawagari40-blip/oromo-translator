"""Evaluation agent — simple scoring utilities for translations."""


class EvaluationAgent:
    def exact_match(self, reference, hypothesis):
        if not reference or not hypothesis:
            return 0.0
        return 1.0 if reference.strip().lower() == hypothesis.strip().lower() else 0.0

    def length_ratio(self, reference, hypothesis):
        ref_len = max(len(reference.strip()), 1)
        hyp_len = len(hypothesis.strip())
        return hyp_len / ref_len

    def evaluate_batch(self, references, hypotheses):
        if not references or not hypotheses:
            return {"exact_match": 0.0, "avg_length_ratio": 0.0}

        n = min(len(references), len(hypotheses))
        em_scores = []
        ratios = []

        for i in range(n):
            em_scores.append(self.exact_match(references[i], hypotheses[i]))
            ratios.append(self.length_ratio(references[i], hypotheses[i]))

        return {
            "exact_match": sum(em_scores) / n,
            "avg_length_ratio": sum(ratios) / n,
        }
