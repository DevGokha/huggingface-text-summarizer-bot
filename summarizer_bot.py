#!/usr/bin/env python3
import argparse
import os
import sys
from datetime import datetime
from typing import List

from transformers import pipeline, AutoTokenizer


def load_summarizer(model_name: str = "facebook/bart-large-cnn"):
    """
    Load a Hugging Face summarization pipeline with the given model.
    Default: BART CNN summarization model.
    """
    print(f"[INFO] Loading model: {model_name} ...")
    try:
        summarizer = pipeline("summarization", model=model_name, tokenizer=model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("[INFO] Model loaded successfully.")
        return summarizer, tokenizer
    except Exception as e:
        print(f"[ERROR] Failed to load model '{model_name}': {e}")
        sys.exit(1)


def read_input_text(args: argparse.Namespace) -> str:
    """
    Read input text either from --text, --file, or stdin.
    Priority: --text > --file > stdin.
    """
    if args.text:
        return args.text

    if args.file:
        if not os.path.exists(args.file):
            print(f"[ERROR] File not found: {args.file}")
            sys.exit(1)
        try:
            with open(args.file, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            print(f"[ERROR] Could not read file: {e}")
            sys.exit(1)

    # If no text and no file, read from stdin
    print("[INFO] Reading from stdin. Press Ctrl+D (Linux/Mac) or Ctrl+Z+Enter (Windows) when done.")
    try:
        return sys.stdin.read()
    except Exception as e:
        print(f"[ERROR] Failed to read from stdin: {e}")
        sys.exit(1)


def word_count(text: str) -> int:
    return len(text.split())


def chunk_text_by_tokens(
    text: str,
    tokenizer,
    max_tokens: int = 900,
    overlap_tokens: int = 100
) -> List[str]:
    """
    Chunk text by tokenizer tokens to respect model max length.
    Default: ~900 tokens per chunk with 100-token overlap.
    """
    print("[INFO] Chunking text for summarization...")
    tokens = tokenizer.encode(text, truncation=False)
    chunks = []

    start = 0
    n_tokens = len(tokens)

    while start < n_tokens:
        end = min(start + max_tokens, n_tokens)
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        chunks.append(chunk_text)
        if end == n_tokens:
            break
        start = end - overlap_tokens  # overlap

    print(f"[INFO] Total chunks created: {len(chunks)}")
    return chunks


def summarize_chunks(
    chunks: List[str],
    summarizer,
    min_length: int,
    max_length: int
) -> str:
    """
    Summarize each chunk and then summarize the concatenation
    of all chunk summaries for a final coherent summary.
    """
    intermediate_summaries = []

    for i, chunk in enumerate(chunks, start=1):
        print(f"[INFO] Summarizing chunk {i}/{len(chunks)} ...")
        try:
            summary = summarizer(
                chunk,
                min_length=min_length,
                max_length=max_length,
                do_sample=False
            )[0]["summary_text"]
            intermediate_summaries.append(summary)
        except Exception as e:
            print(f"[ERROR] Failed to summarize chunk {i}: {e}")
            continue

    if not intermediate_summaries:
        print("[ERROR] No summaries generated. Exiting.")
        sys.exit(1)

    if len(intermediate_summaries) == 1:
        final_summary = intermediate_summaries[0]
    else:
        print("[INFO] Generating final summary from intermediate summaries...")
        combined = " ".join(intermediate_summaries)
        try:
            final = summarizer(
                combined,
                min_length=min_length,
                max_length=max_length,
                do_sample=False
            )[0]["summary_text"]
            final_summary = final
        except Exception as e:
            print(f"[WARN] Failed to summarize combined summaries, using concatenated summaries: {e}")
            final_summary = combined

    return final_summary


def get_length_config(length_option: str):
    """
    Map a qualitative length option to numeric min/max length.
    """
    length_option = length_option.lower()
    if length_option == "short":
        return 60, 120      # ~short
    elif length_option == "medium":
        return 100, 200     # ~medium
    elif length_option == "long":
        return 150, 260     # ~long
    else:
        return 100, 200


def save_summary(summary: str, output_path: str = None) -> str:
    """
    Save summary to a file. If output_path is None,
    create a timestamped summary file.
    """
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"summary_{timestamp}.txt"

    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(summary)
        print(f"[INFO] Summary saved to: {output_path}")
    except Exception as e:
        print(f"[ERROR] Failed to save summary: {e}")

    return output_path


def detect_language_very_basic(text: str) -> str:
    """
    Very basic 'language detection' placeholder (bonus).
    """
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
    if ascii_ratio > 0.9:
        return "en (likely English)"
    return "unknown / mixed"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Hugging Face Text Summarizer Bot (BART/T5-based CLI summarizer)"
    )

    input_group = parser.add_mutually_exclusive_group(required=False)
    input_group.add_argument(
        "--text",
        type=str,
        help="Raw text to summarize (surround with quotes)."
    )
    input_group.add_argument(
        "--file",
        type=str,
        help="Path to a text file to summarize."
    )

    parser.add_argument(
        "--model",
        type=str,
        default="facebook/bart-large-cnn",
        help="Hugging Face model name (default: facebook/bart-large-cnn)."
    )

    parser.add_argument(
        "--length",
        type=str,
        choices=["short", "medium", "long"],
        default="medium",
        help="Desired summary length: short, medium, or long. (default: medium)"
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Output file path for saving the summary. If not set, uses summary_TIMESTAMP.txt"
    )

    parser.add_argument(
        "--show-lang",
        action="store_true",
        help="(Bonus) Show basic language detection guess."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    text = read_input_text(args)
    if not text.strip():
        print("[ERROR] No input text provided.")
        sys.exit(1)

    wc = word_count(text)
    print(f"[INFO] Input length: ~{wc} words")

    if args.show_lang:
        lang_guess = detect_language_very_basic(text)
        print(f"[INFO] Language guess: {lang_guess}")

    summarizer, tokenizer = load_summarizer(args.model)

    min_len, max_len = get_length_config(args.length)
    print(f"[INFO] Using summary length config -> min_length={min_len}, max_length={max_len}")

    if wc > 700:
        chunks = chunk_text_by_tokens(text, tokenizer)
    else:
        chunks = [text]

    final_summary = summarize_chunks(chunks, summarizer, min_len, max_len)

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(final_summary)
    print("=" * 60 + "\n")

    save_summary(final_summary, args.output)


if __name__ == "__main__":
    main()


# python summarizer_bot.py --file samples/input4.txt --length medium --output samples/summary4.txt
