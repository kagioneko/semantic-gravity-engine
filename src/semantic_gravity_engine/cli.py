from __future__ import annotations

import argparse

from .engine import SemanticGravityEngine


def build_demo_engine(threshold: float) -> SemanticGravityEngine:
    engine = SemanticGravityEngine(threshold=threshold, G=1.0, decay_rate=0.15)
    engine.add_memory(
        "The user is designing a Semantic Gravity Engine.",
        [0.95, 0.05, 0.0],
        base_mass=2.0,
        turn=1,
    )
    engine.add_memory(
        "The user mentioned repository naming and README formulas.",
        [0.75, 0.2, 0.05],
        base_mass=1.5,
        turn=4,
    )
    engine.add_memory(
        "The user asked about unrelated CSS styling last week.",
        [0.0, 0.1, 0.9],
        base_mass=1.0,
        turn=2,
    )
    return engine


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a Semantic Gravity Engine context-selection demo."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=100.0,
        help="Event horizon threshold. Higher values select fewer memories.",
    )
    parser.add_argument(
        "--now",
        type=float,
        default=5.0,
        help="Current logical turn used for time decay.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Maximum number of selected memories to print.",
    )
    args = parser.parse_args()

    engine = build_demo_engine(args.threshold)
    query_vector = [1.0, 0.0, 0.0]
    results = engine.calculate_gravity(query_vector, now=args.now, top_k=args.top_k)

    print("Selected context:")
    for result in results:
        print(
            f"- Fg={result.gravity:.2f}, r={result.distance:.3f}, "
            f"mass={result.current_mass:.3f}: {result.text}"
        )

    print()
    print(
        engine.build_prompt(
            "Can we actually build this as a repo?",
            query_vector,
            now=args.now,
            system_prompt="You are a pragmatic engineering assistant.",
            top_k=args.top_k,
        )
    )


if __name__ == "__main__":
    main()
