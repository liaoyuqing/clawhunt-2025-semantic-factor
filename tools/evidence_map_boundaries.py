"""AC1 evidence: print the factor mapping around both thresholds."""
from __future__ import annotations

import os

from app.semantic.config import SemanticConfig
from app.semantic.mapping import mapping_branch, similarity_to_score, score_with_config

DEFAULT = SemanticConfig()
CASES = [0.0, 0.10, 0.29, 0.30, 0.31, 0.575, 0.70, 0.85, 0.86, 1.0]


def main() -> int:
    print("thresholds low=%.2f high=%.2f (closed: cos <= low -> 0, cos >= high -> 1, (low, high) linear)" % (DEFAULT.low, DEFAULT.high))
    print("cosine | score")
    for cosine in CASES:
        print("%.6f | %.6f" % (cosine, similarity_to_score(cosine, DEFAULT.low, DEFAULT.high)))
    print("endpoint branch check: cos <= low -> 0, cos >= high -> 1, (low, high) linear")
    for cosine in (0.299999, 0.30, 0.85, 0.850001):
        print(
            "cos=%.6f -> %.6f branch=%s"
            % (
                cosine,
                similarity_to_score(cosine, DEFAULT.low, DEFAULT.high),
                mapping_branch(cosine, DEFAULT.low, DEFAULT.high),
            )
        )
    custom = SemanticConfig(low=0.50, high=0.90)
    print("custom thresholds low=0.50 high=0.90")
    for cosine in (0.499, 0.50, 0.70, 0.90, 0.901):
        print("%.6f | %.6f" % (cosine, score_with_config(cosine, custom)))
    os.environ["SEM_SIM_LOW"] = "0.20"
    os.environ["SEM_SIM_HIGH"] = "0.80"
    env_config = SemanticConfig.from_env()
    print("env SEM_SIM_LOW=0.20 SEM_SIM_HIGH=0.80 -> low=%.2f high=%.2f 0.50 -> %.6f" % (env_config.low, env_config.high, score_with_config(0.50, env_config)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())