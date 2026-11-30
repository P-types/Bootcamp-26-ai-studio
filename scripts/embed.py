from __future__ import annotations

import argparse

from carevoice.search import (
    DEFAULT_FAQ_PATH,
    DEFAULT_MODEL_NAME,
    DEFAULT_QDRANT_PATH,
    embed_faqs,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Embed CareVoice FAQs into local Qdrant.")
    parser.add_argument("--faqs", default=DEFAULT_FAQ_PATH)
    parser.add_argument("--db", default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    args = parser.parse_args()

    count = embed_faqs(faq_path=args.faqs, qdrant_path=args.db, model_name=args.model)
    print(f"Embedded and stored {count} FAQs in {args.db}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
