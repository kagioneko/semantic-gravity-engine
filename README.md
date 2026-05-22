# Semantic Gravity Engine (SGE)

> A tiny local gravity model for pulling the right memories into an LLM prompt.

Semantic Gravity Engine (SGE) is a small local context-selection engine.
It treats the latest user query as a temporary gravity source and pulls only
the memories whose semantic relevance and current mass are strong enough to
cross the event horizon.

This is not a replacement for RAG. It is a lightweight scoring layer that
blends vector similarity, time decay, and importance into one controllable
retrieval model.

## What It Does

SGE ranks memories with a physics-flavored score:

- semantic similarity becomes distance
- importance becomes mass
- recency changes mass over time
- a threshold becomes the event horizon

The result is a compact context layer you can run before an LLM call.

## Core Model

Past logs live in a context universe:

- `q`: query vector
- `v_i`: memory vector
- `M_i`: current semantic mass of memory `i`
- `r_i`: semantic distance between query and memory
- `F_g`: semantic gravity score

The engine computes:

```text
r_i = max(1 - cosine_similarity(q, v_i), epsilon)
M_i(t) = base_mass_i * exp(-decay_rate * age_i)
F_g(i) = G * (query_mass * M_i(t)) / (r_i ^ distance_power)
```

Memories with `F_g >= threshold` are pulled into the prompt. Others remain
outside the event horizon for that request.

## Pipeline

```text
[User input] -> [Embed query] -> [Gravity source]
                                      |
[Memory pool] -> [Time-decayed mass] -+-> [Gravity scoring]
                                      |
[LLM prompt] <- [Top memories by Fg] <-+
```

## Install

```bash
python -m pip install -e .
```

For tests:

```bash
python -m pip install -e ".[dev]"
pytest
```

## CLI Demo

After installation:

```bash
sge-demo
```

Or without installing the console script:

```bash
python examples/demo.py
```

Tune the event horizon:

```bash
sge-demo --threshold 100 --top-k 3
```

## Quick Start

```python
import numpy as np

from semantic_gravity_engine import SemanticGravityEngine

engine = SemanticGravityEngine(threshold=10.0, decay_rate=0.05)

engine.add_memory(
    text="The user is designing a Semantic Gravity Engine.",
    vector=np.array([0.9, 0.1, 0.0]),
    base_mass=2.0,
    turn=1,
)

engine.add_memory(
    text="The user also asked about unrelated CSS layout.",
    vector=np.array([0.0, 0.1, 0.9]),
    base_mass=1.0,
    turn=2,
)

query_vector = np.array([1.0, 0.0, 0.0])

contexts = engine.calculate_gravity(
    query_vector=query_vector,
    now=3,
    top_k=3,
)

for item in contexts:
    print(item.gravity, item.text)
```

## Prompt Builder

```python
prompt = engine.build_prompt(
    user_input="Can we actually build the SGE repo?",
    query_vector=query_vector,
    now=3,
    system_prompt="You are a pragmatic engineering assistant.",
    top_k=5,
)
```

The generated prompt contains the selected memory snippets in gravity order.

## Tuning

- `threshold`: event horizon. Raise it to select fewer memories.
- `G`: gravity constant. Raise it to pull in more history globally.
- `decay_rate`: forgetting coefficient. Raise it for short-term focus.
- `query_mass`: strength of the current query as a gravity source.
- `distance_power`: usually `2.0`, matching inverse-square gravity.

## Why This Differs From Plain Similarity Search

Similarity-only retrieval asks:

```text
Which memories are closest to the query?
```

SGE asks:

```text
Which memories have enough gravitational force right now?
```

That lets a fresh, moderately related memory outrank an old, highly related
memory when recency matters, while still allowing high-mass important memories
to survive decay.

## Project Status

This is intentionally small:

- no embedding provider lock-in
- no vector database requirement
- no background service
- just NumPy, JSON persistence, and prompt assembly

Bring your own embeddings from OpenAI, SentenceTransformers, llama.cpp, or any
local vectorizer that returns a one-dimensional numeric vector.

## License

MIT
