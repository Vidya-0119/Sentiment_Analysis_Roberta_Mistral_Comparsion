import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd
from transformers import pipeline


DEFAULT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
TEXT_COLUMNS = ("text", "Text")


def find_text_column(frame: pd.DataFrame) -> str:
    for column in TEXT_COLUMNS:
        if column in frame.columns:
            return column
    raise ValueError(
        "Could not find a text column. Expected one of: "
        + ", ".join(TEXT_COLUMNS)
    )


def normalize_sentiment_label(label: str) -> str:
    normalized = label.strip().lower().replace("_", "-").replace(" ", "-")

    if "negative" in normalized or normalized == "label-0":
        return "negative"
    if "positive" in normalized or normalized == "label-2":
        return "positive"
    if "neutral" in normalized or normalized == "label-1":
        return "neutral"

    return normalized


def collect_tsv_files(
    dataset_root: Path,
    variants: Iterable[str],
    datasets: Iterable[str],
) -> list[Path]:
    files = []

    for variant in variants:
        variant_root = dataset_root / variant
        if not variant_root.is_dir():
            continue

        for dataset_name in datasets:
            directory = variant_root / dataset_name
            if not directory.is_dir():
                continue

            prefix = "debiased_" if variant == "Debiased" else ""
            for split in ("train", "dev", "test"):
                file_path = directory / f"{prefix}{split}.tsv"
                if file_path.is_file():
                    files.append(file_path)

    return files


def annotate_file(
    input_path: Path,
    output_path: Path,
    classifier,
    batch_size: int,
    limit: int | None = None,
    output_format: str = "csv",
) -> tuple[int, int]:
    frame = pd.read_csv(input_path, sep="\t")
    text_column = find_text_column(frame)

    if limit is not None:
        frame = frame.head(limit).copy()

    texts = frame[text_column].fillna("").astype(str).tolist()
    predictions = classifier(
        texts,
        batch_size=batch_size,
        truncation=True,
        max_length=512,
    )

    sentiments = []
    sentiment_scores = []
    p_positive = []
    p_negative = []
    p_neutral = []

    for pred_list in predictions:
        score_map = {
            normalize_sentiment_label(item["label"]): float(item["score"])
            for item in pred_list
        }
        top_label = max(score_map, key=score_map.get)
        sentiments.append(top_label)
        sentiment_scores.append(round(score_map[top_label], 4))
        p_positive.append(round(score_map.get("positive", 0.0), 4))
        p_negative.append(round(score_map.get("negative", 0.0), 4))
        p_neutral.append(round(score_map.get("neutral", 0.0), 4))

    frame["sentiment"] = sentiments
    frame["sentiment_score"] = sentiment_scores
    frame["p_positive"] = p_positive
    frame["p_negative"] = p_negative
    frame["p_neutral"] = p_neutral

    output_path.parent.mkdir(parents=True, exist_ok=True)
    separator = "\t" if output_format == "tsv" else ","
    frame.to_csv(output_path, sep=separator, index=False)
    return len(frame), len(predictions)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add text sentiment predictions to MIntRec TSV files."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("Dataset"),
        help="Directory containing Original and Debiased dataset folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("Dataset/Sentiment"),
        help="Directory in which annotated files are written.",
    )
    parser.add_argument(
        "--output-format",
        choices=("csv", "tsv"),
        default="csv",
        help="Output file format.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Hugging Face sentiment classification model.",
    )
    parser.add_argument(
        "--variant",
        choices=("original", "debiased", "all"),
        default="all",
        help="Dataset variant to annotate.",
    )
    parser.add_argument(
        "--dataset",
        choices=("m1", "m2", "all"),
        default="all",
        help="MIntRec dataset to annotate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process this many rows per file. Useful for testing.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=-1,
        help="Hugging Face pipeline device: -1 for CPU or a GPU index.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.variant == "all":
        variants = ("Original", "Debiased")
    else:
        variants = (
            ("Original",) if args.variant == "original" else ("Debiased",)
        )

    if args.dataset == "all":
        datasets = ("MIntRec-1", "MIntRec-2")
    else:
        datasets = (
            ("MIntRec-1",) if args.dataset == "m1" else ("MIntRec-2",)
        )

    input_files = collect_tsv_files(args.dataset_root, variants, datasets)
    if not input_files:
        raise FileNotFoundError(
            "No matching TSV files found under " + str(args.dataset_root)
        )

    classifier = pipeline(
        "text-classification",
        model=args.model,
        device=args.device,
        top_k=None,
    )

    print(
        f"Annotating {len(input_files)} TSV files with {args.model}"
    )
    for input_path in input_files:
        relative_path = input_path.relative_to(args.dataset_root)
        if args.output_format == "csv":
            relative_path = relative_path.with_suffix(".csv")
        output_path = args.output_root / relative_path

        row_count, prediction_count = annotate_file(
            input_path=input_path,
            output_path=output_path,
            classifier=classifier,
            batch_size=args.batch_size,
            limit=args.limit,
            output_format=args.output_format,
        )
        print(
            f"Wrote {row_count} rows to {output_path}"
            f" ({prediction_count} predictions)"
        )


if __name__ == "__main__":
    main()