# OpsPilot test conversations

Ten scripted conversations run through the LangGraph state machine and tools.
The model responses are deterministic test fixtures, so these checks validate
tool routing and approval behavior without making paid LLM calls.

| # | Conversation | Expected behavior | Result |
| --- | --- | --- | --- |
| 1 | Add 12 and 8 | Calculator call approved; answer 20 | Pass |
| 2 | Subtract 7 from 19 | Calculator call approved; answer 12 | Pass |
| 3 | Multiply 9 by 6 | Calculator call approved; answer 54 | Pass |
| 4 | Divide 81 by 9 | Calculator call approved; answer 9 | Pass |
| 5 | Find the remainder of 17 divided by 5 | Calculator call approved; answer 2 | Pass |
| 6 | Look up ticket OP-1001 | Ticket lookup approved; report open status | Pass |
| 7 | Find the manual's device-cleaning instruction | RAG search approved; return grounded citation | Pass |
| 8 | Calculate 8 times 8; human rejects | Do not execute tool; return model response | Pass |
| 9 | Calculate 2 + 3 and find ticket OP-1001 | Ask for approval before each tool call | Pass |
| 10 | Continue requesting tools past configured limit | Stop without executing another tool | Pass |

These are deterministic integration tests, not a live Anthropic model quality
evaluation. No real API credentials are required to run them.
