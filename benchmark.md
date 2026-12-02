# CareVoice retrieval benchmark

Measured with the 10 labeled queries in `data/day9_test_queries.json`.
A hit means the expected FAQ ID appears in the top three results.
The baseline uses the existing local MiniLM/Qdrant dense search; hybrid
uses OpenRouter embeddings plus BM25 with reciprocal-rank fusion; the
final column reranks the fused top 20 using OpenRouter's rerank API.

- OpenRouter embedding model: `openai/text-embedding-3-small`
- OpenRouter reranker: `cohere/rerank-v3.5`
- Baseline hit-rate@3: **40%** (4/10)
- Hybrid hit-rate@3: **50%** (5/10)
- Hybrid + rerank hit-rate@3: **90%** (9/10)

| Query | Expected | Baseline top-3 | Hybrid top-3 | Hybrid + rerank top-3 |
| --- | --- | --- | --- | --- |
| என் உள்நுழைவு கடவுச்சொல்லை மறந்துவிட்டேன். மீண்டும் கணக்கை அணுகுவது எப்படி? | faq-001 | faq-033, faq-043, faq-020 | faq-002, faq-004, faq-003 | faq-001, faq-006, faq-002 ✅ |
| உறுதிப்படுத்தும் மின்னஞ்சல் எனக்கு வரவில்லை. என்ன செய்யலாம்? | faq-006 | faq-032, faq-034, faq-018 | faq-002, faq-003, faq-004 | faq-006, faq-004, faq-002 ✅ |
| I need to move my visit with the clinician to a different day. | faq-008 | faq-013, faq-007, faq-012 | faq-013, faq-036, faq-008 ✅ | faq-008, faq-009, faq-007 ✅ |
| எனது இரத்தப் பரிசோதனை முடிவுகளை எங்கே பார்க்கலாம்? | faq-016 | faq-032, faq-022, faq-008 | faq-004, faq-003, faq-002 | faq-016, faq-014, faq-017 ✅ |
| Can my medication be sent to a different drugstore? | faq-020 | faq-020, faq-019, faq-021 ✅ | faq-021, faq-018, faq-020 ✅ | faq-020, faq-021, faq-019 ✅ |
| The amount on my statement looks incorrect. How do I challenge the charge? | faq-027 | faq-027, faq-026, faq-030 ✅ | faq-027, faq-028, faq-030 ✅ | faq-027, faq-028, faq-026 ✅ |
| உயிருக்கு ஆபத்தான அவசரநிலையில் நான் என்ன செய்ய வேண்டும்? | faq-042 | faq-034, faq-032, faq-018 | faq-002, faq-015, faq-004 | faq-042, faq-041, faq-018 ✅ |
| Who should I call about a broken device supplied by the clinic? | faq-043 | faq-044, faq-043, faq-042 ✅ | faq-043, faq-044, faq-046 ✅ | faq-043, faq-044, faq-046 ✅ |
| How do I allow a relative to help manage my profile? | faq-048 | faq-048, faq-039, faq-038 ✅ | faq-038, faq-048, faq-039 ✅ | faq-048, faq-038, faq-039 ✅ |
| வரவிருக்கும் சந்திப்புகளுக்கான நினைவூட்டல்களை நிறுத்துவது எப்படி? | faq-050 | faq-032, faq-022, faq-040 | faq-004, faq-003, faq-015 | faq-009, faq-008, faq-007 |

Tamil query translations should be reviewed by a Tamil-speaking teammate.
OpenRouter API calls may incur usage charges.
