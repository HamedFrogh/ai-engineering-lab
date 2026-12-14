"""The benchmark's traffic: questions with hand labels, paraphrases and deliberate near-misses.

Each intent is one question asked several ways. `label` is what a careful engineer would route it to:
"simple" (a small model is enough) or "complex" (worth a frontier model). Near-miss intents (France vs
Spain, 5 km vs 50 km, Python vs Java swapped) exist to catch a cache that serves the wrong answer.
A few prompts are hard on purpose, so the router's accuracy is measured, not assumed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Intent:
    id: str
    label: str  # simple | complex
    variants: tuple[str, ...]
    pii: tuple[str, ...] = ()  # strings that must never reach a provider


MEETING_NOTES = (
    "Weekly platform sync. Attendees: platform, payments, search. The payments team reported that card "
    "authorisation latency rose from 180 ms to 420 ms at p95 after the Tuesday release; they suspect the "
    "new fraud-scoring call that now runs synchronously. Search wants to move the nightly index rebuild to "
    "an incremental job because the full rebuild now takes five hours and collides with the European "
    "morning peak. Platform proposed a shared feature-flag service to replace three ad-hoc config files, "
    "but nobody owns it yet. Budget: the cloud bill grew 14 percent month over month, mostly from log "
    "storage; one option is to drop debug logs after seven days and sample info logs at ten percent. "
    "Hiring: two backend roles are open, interviews start next week. Risks: the TLS certificate for the "
    "partner API expires on the 30th and the renewal script failed silently last quarter. Decisions are "
    "still pending on the fraud-scoring call, the flag service owner and the log retention policy."
)

INTENTS: tuple[Intent, ...] = (
    # --- simple: lookups, definitions, short rewrites -------------------------------------------
    Intent(
        "capital_france",
        "simple",
        (
            "What is the capital of France?",
            "whats the capital of france",
            "Can you tell me the capital of France please?",
        ),
    ),
    Intent("capital_spain", "simple", ("What is the capital of Spain?", "what's the capital of Spain")),
    Intent("km_5", "simple", ("Convert 5 km to miles", "convert 5 KM to miles.", "Please convert 5 km to miles")),
    Intent("km_50", "simple", ("Convert 50 km to miles", "convert 50 km to miles?")),
    Intent("miles_5", "simple", ("Convert 5 miles to km",)),
    Intent("http_404", "simple", ("What does HTTP status 404 mean?", "whats http status 404 mean")),
    Intent("http_403", "simple", ("What does HTTP status 403 mean?",)),
    Intent(
        "hello_es",
        "simple",
        (
            "Translate 'good morning' into Spanish",
            "Please translate 'good morning' into Spanish.",
        ),
    ),
    Intent("hello_fr", "simple", ("Translate 'good morning' into French",)),
    Intent("py_java", "simple", ("Is Python faster than Java?", "is python faster than java")),
    Intent("java_py", "simple", ("Is Java faster than Python?",)),
    Intent("node_modules", "simple", ("Is it safe to delete node_modules?", "is it safe to delete node_modules")),
    Intent("node_modules_not", "simple", ("Is it not safe to delete node_modules?",)),
    Intent("json", "simple", ("What is JSON?", "what's JSON", "Quick question: what is JSON?")),
    Intent("yaml", "simple", ("What is YAML?",)),
    Intent("git_undo", "simple", ("How do I undo the last git commit?", "how do i undo the last git commit")),
    Intent("git_rename", "simple", ("How do I rename a git branch?",)),
    Intent("feb_2028", "simple", ("How many days are in February 2028?", "how many days are in february 2028")),
    Intent("feb_2027", "simple", ("How many days are in February 2027?",)),
    Intent("tcp_udp", "simple", ("What is the difference between TCP and UDP?",)),
    Intent("almaty_tz", "simple", ("What is the UTC offset of Almaty?",)),
    Intent("synonym_fast", "simple", ("Give me a synonym for fast", "give me a synonym for fast.")),
    Intent("boil_f", "simple", ("At what temperature does water boil in Fahrenheit?",)),
    Intent("docker_ps", "simple", ("What does docker ps show?",)),
    Intent("trip", "simple", ("Plan a 3-day trip to Almaty",)),  # says "plan" but is light work
    Intent("design_name", "simple", ("Suggest a name for our design system",)),
    Intent(
        "reply_email",
        "simple",
        ("Draft a two-line reply to jane.doe@example.com confirming the Tuesday meeting",),
        pii=("jane.doe@example.com",),
    ),
    Intent(
        "card_charge",
        "simple",
        ("My card 4111 1111 1111 1111 was charged twice. What should I ask my bank?",),
        pii=("4111 1111 1111 1111",),
    ),
    Intent(
        "call_me",
        "simple",
        ("Summarize in one line: please call me on +7 705 225 1234 about invoice 88231",),
        pii=("+7 705 225 1234",),
    ),
    Intent(
        "leaked_key",
        "simple",
        ("Why does my script fail with key sk-live-9f8e7d6c5b4a39281706 when calling the API?",),
        pii=("sk-live-9f8e7d6c5b4a39281706",),
    ),
    # --- complex: reasoning, design, code, long context -------------------------------------------
    Intent(
        "kafka_sqs",
        "complex",
        (
            "Analyze the trade-offs between Kafka and SQS for an order pipeline and propose a migration plan.",
            "analyze the trade-offs between kafka and sqs for an order pipeline and propose a migration plan",
        ),
    ),
    Intent(
        "debug_none", "complex", ("Why does this function return None?\n```python\ndef add(a, b):\n    a + b\n```",)
    ),
    Intent(
        "rate_limiter",
        "complex",
        ("Design a distributed rate limiter for 10k requests per second and explain the trade-offs.",),
    ),
    Intent(
        "sql_opt",
        "complex",
        (
            "Optimize this query: SELECT * FROM orders o JOIN users u ON u.id = o.user_id "
            "WHERE o.status = 'open' ORDER BY o.created_at DESC",
        ),
    ),
    Intent("sqrt2", "complex", ("Prove that the square root of 2 is irrational, step by step.",)),
    Intent(
        "refactor_js",
        "complex",
        ("Refactor this to be testable:\n```js\nfunction save(user) { db.write(user); mail.send(user.email); }\n```",),
    ),
    Intent(
        "pg_mongo",
        "complex",
        ("Compare PostgreSQL and MongoDB for a multi-tenant SaaS and recommend one, with pros and cons.",),
    ),
    Intent(
        "rca_latency",
        "complex",
        (
            "Our p95 latency doubled after a deploy. Plan the investigation:\n1. what to check first\n"
            "2. which metrics to compare\n3. how to confirm the root cause\n4. how to roll back safely",
        ),
    ),
    Intent(
        "notes_summary",
        "complex",
        ("Summarize these meeting notes into decisions, owners and risks:\n\n" + MEETING_NOTES * 2,),
    ),
    Intent("transcoding", "complex", ("Design the architecture for a video transcoding service on Kubernetes.",)),
    Intent(
        "rag_vs_ft",
        "complex",
        (
            "Evaluate whether we should fine-tune or use RAG for our support bot, "
            "considering cost, latency and accuracy.",
        ),
    ),
    # Hard cases: genuinely complex, but with none of the surface signals the heuristic looks for.
    Intent(
        "jvm_gc",
        "complex",
        ("Explain in depth how garbage collection works in the JVM, including generational collection, G1 and ZGC.",),
    ),
    Intent("mutex", "complex", ("1. What is a mutex?\n2. What is a semaphore?\n3. When would you use each one?",)),
)


# The long tail: questions asked once. Real traffic is mostly this, and no cache can help with it.
_TERMS = (
    "idempotency",
    "backpressure",
    "eventual consistency",
    "a race condition",
    "memoization",
    "sharding",
    "a bloom filter",
    "tail latency",
    "a deadlock",
    "connection pooling",
    "a feature flag",
    "blue-green deploys",
    "a dead letter queue",
    "an embedding",
    "tokenization",
    "quantization",
    "a vector index",
    "overfitting",
    "a canary release",
    "rate limiting",
    "a webhook",
    "a CRDT",
    "a write-ahead log",
    "a circuit breaker",
)
_AUDIENCES = ("a new hire", "a product manager", "a student", "a designer", "my manager", "a customer")
_SYSTEMS = (
    "URL shortener",
    "notification service",
    "chat backend",
    "feature store",
    "image thumbnail pipeline",
    "audit log",
    "search autocomplete",
    "payments ledger",
    "metrics pipeline",
    "job scheduler",
)
_CONSTRAINTS = (
    "strict ordering per user",
    "a 50 ms p99 budget",
    "multi-region failover",
    "exactly-once delivery",
    "a tight cloud budget",
    "GDPR data residency",
)


def long_tail(rng, n: int) -> Intent:
    """A one-off question. Ids are unique per text, so a repeat of the same text is the same intent."""
    if rng.random() < 0.7:
        text = f"Explain {rng.choice(_TERMS)} to {rng.choice(_AUDIENCES)} in two sentences. (ticket {n})"
        return Intent(f"tail:{text}", "simple", (text,))
    rps = rng.choice((500, 2000, 10_000, 50_000))
    text = (
        f"Design a {rng.choice(_SYSTEMS)} for {rps} requests per second with {rng.choice(_CONSTRAINTS)}, "
        f"and explain the trade-offs. (ticket {n})"
    )
    return Intent(f"tail:{text}", "complex", (text,))
