import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


DEFAULT_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
TEXT_COLUMNS = ("text", "Text")


def find_text_column(frame: pd.DataFrame) -> str:
    for column in TEXT_COLUMNS:
        if column in frame.columns:
            return column
    raise ValueError(
        "Could not find a text column. Expected one of: "
        + ", ".join(TEXT_COLUMNS)
    )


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


def load_mistral(model_id: str):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()
    return tokenizer, model


def predict_sentiment(text: str, tokenizer, model) -> str:
    prompt = (
        "[INST] Classify the sentiment of the following text as strictly one word: "
        f"positive, negative, or neutral.\n\nText: {text}\nSentiment: [/INST]"
    )
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=512
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=5,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip().lower()

    for label in ("positive", "negative", "neutral"):
        if label in response:
            return label
    return "neutral"


def annotate_file(
    input_path: Path,
    output_path: Path,
    tokenizer,
    model,
    limit: int | None = None,
    output_format: str = "csv",
) -> int:
    frame = pd.read_csv(input_path, sep="\t")
    text_column = find_text_column(frame)

    if limit is not None:
        frame = frame.head(limit).copy()

    texts = frame[text_column].fillna("").astype(str).tolist()
    sentiments = [
        predict_sentiment(text, tokenizer, model)
        for text in tqdm(texts, desc=input_path.name)
    ]

    frame["sentiment"] = sentiments

    output_path.parent.mkdir(parents=True, exist_ok=True)
    separator = "\t" if output_format == "tsv" else ","
    frame.to_csv(output_path, sep=separator, index=False)
    return len(frame)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add Mistral-7B sentiment predictions to MIntRec TSV files."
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
        default=Path("Dataset/Sentiment_Mistral"),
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
        help="Hugging Face causal LM model ID.",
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
        "--limit",
        type=int,
        default=None,
        help="Only process this many rows per file. Useful for testing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    variants = (
        ("Original", "Debiased")
        if args.variant == "all"
        else (("Original",) if args.variant == "original" else ("Debiased",))
    )
    datasets = (
        ("MIntRec-1", "MIntRec-2")
        if args.dataset == "all"
        else (("MIntRec-1",) if args.dataset == "m1" else ("MIntRec-2",))
    )

    input_files = collect_tsv_files(args.dataset_root, variants, datasets)
    if not input_files:
        raise FileNotFoundError(
            "No matching TSV files found under " + str(args.dataset_root)
        )

    print(f"Loading {args.model} in 4-bit...")
    tokenizer, model = load_mistral(args.model)

    print(f"Annotating {len(input_files)} TSV files with {args.model}")
    for input_path in input_files:
        relative_path = input_path.relative_to(args.dataset_root)
        if args.output_format == "csv":
            relative_path = relative_path.with_suffix(".csv")
        output_path = args.output_root / relative_path

        row_count = annotate_file(
            input_path=input_path,
            output_path=output_path,
            tokenizer=tokenizer,
            model=model,
            limit=args.limit,
            output_format=args.output_format,
        )
        print(f"Wrote {row_count} rows to {output_path}")


if __name__ == "__main__":
    main()