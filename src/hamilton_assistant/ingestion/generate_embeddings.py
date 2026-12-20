import argparse
import os
from decimal import Decimal

from dotenv import load_dotenv
from openai import OpenAI

from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    OpenAIEmbeddingProvider,
)
from hamilton_assistant.ingestion.embedding_cost_service import (
    EmbeddingCostService,
)
from hamilton_assistant.ingestion.embedding_pipeline import (
    EmbeddingPipeline,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate embeddings for Hamilton City Assistant documents."
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Perform live embedding API requests. Default is dry-run.",
    )

    parser.add_argument(
        "--max-chunks",
        type=int,
        help="Maximum number of chunks to process.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of chunks per API request. Default: 10.",
    )

    return parser


def main() -> None:
    load_dotenv()

    parser = build_parser()
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero.")

    if args.max_chunks is not None and args.max_chunks <= 0:
        parser.error("--max-chunks must be greater than zero.")

    if args.execute and args.max_chunks is None:
        parser.error("Live execution requires --max-chunks. Choose an explicit limit.")

    model = DEFAULT_EMBEDDING_MODEL

    cost_service = EmbeddingCostService()

    estimate = cost_service.estimate_missing_embeddings(
        max_chunks=args.max_chunks,
    )

    print("\nHamilton City Assistant - Embedding Generation")
    print("----------------------------------------------")
    print(f"Model: {model}")
    print(f"Missing chunks selected: {estimate.chunks:,}")
    print(f"Estimated tokens: {estimate.total_tokens:,}")
    print(f"Estimated cost: ${estimate.estimated_cost_usd} USD")
    print(f"Batch size: {args.batch_size}")

    if not args.execute:
        print("\nDRY RUN: No API requests or embedding writes performed.")
        return

    if not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY was not found.")

    if estimate.chunks == 0:
        print("\nNo missing embeddings. Nothing to process.")
        return

    print(
        "\nThis operation will send selected City webpage chunks "
        "to the OpenAI Embeddings API."
    )

    confirmation = input(
        f"Generate embeddings for up to {estimate.chunks} chunks? Type 'yes': "
    )

    if confirmation.strip().lower() != "yes":
        print("Cancelled. No API requests were made.")
        return

    client = OpenAI(timeout=30.0)

    provider = OpenAIEmbeddingProvider(
        client=client,
        model=model,
        dimensions=1536,
    )

    pipeline = EmbeddingPipeline(
        provider=provider,
        batch_size=args.batch_size,
    )

    result = pipeline.run(
        model=model,
        max_chunks=args.max_chunks,
        dry_run=False,
    )

    actual_cost = (
        Decimal(result.total_tokens)
        * estimate.price_per_million_tokens
        / Decimal(1000000)
    )

    print("\nEmbedding generation completed")
    print("--------------------------------")
    print(f"Chunks processed: {result.chunks_processed:,}")
    print(f"Batches processed: {result.batches_processed:,}")
    print(f"Tokens used: {result.total_tokens:,}")
    print(f"Estimated actual cost: ${actual_cost:.8f} USD")


if __name__ == "__main__":
    main()
