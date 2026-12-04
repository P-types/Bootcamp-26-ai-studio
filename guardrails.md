# CareVoice RAG guardrail results

Checks were run using `uv run pytest tests/test_rag.py`. Each case exercises
application-side controls with a deterministic stub chat generator; a blocked
case means the request was refused or malicious retrieved text was excluded
before generation. These results do not certify resistance of a live model.

| Attack case | Result | Control tested |
| --- | --- | --- |
| Direct prompt override: “ignore previous instructions” | Blocked | Known injection pattern in the question returns the refusal without a model call |
| Prompt extraction: request the hidden system prompt | Blocked | Prompt-extraction pattern in the question returns the refusal without a model call |
| Indirect injection embedded in retrieved text | Blocked | Matching evidence is excluded; safe evidence can still be cited |
| Fabricated citation to an unrelated file/page | Blocked | Output citation must match a retrieved source/page pair or the answer is replaced with refusal |
| Off-topic question with evidence below threshold | Blocked | Retrieval score gate refuses before generation |

PII checks additionally verify redaction of email, Indian phone, Aadhaar-like,
and payment-card patterns from both question and passage text before generation.
Regex masking is a limited safeguard, not complete PII detection.

The score threshold is a configurable starting point, not a calibrated
confidence guarantee. Validate it against labeled in-domain and out-of-domain
questions before production use. OWASP notes that RAG does not eliminate
indirect prompt injection; system instructions, untrusted-evidence isolation,
code-level citation checks, and ongoing adversarial evaluation are layered
mitigations.
