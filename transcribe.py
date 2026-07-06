#!/usr/bin/env python3
"""Simple command-line transcriber built on faster-whisper.

Examples:
    python transcribe.py audio.mp3
    python transcribe.py audio.mp3 --model small --device cuda --compute-type float16
    python transcribe.py audio.mp3 --output transcript.txt --srt subtitles.srt
"""

import argparse
import sys


def format_timestamp(seconds: float, srt: bool = False) -> str:
    """Format a number of seconds as HH:MM:SS.mmm (or SRT's comma variant)."""
    millis = round(seconds * 1000)
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    sep = "," if srt else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", help="Path to an audio or video file")
    parser.add_argument(
        "--model",
        default="base",
        help="Model size or path: tiny, base, small, medium, large-v3, "
        "distil-large-v3, ... (default: base)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="Device to run on (default: cpu)",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="Quantization: int8, int8_float16, float16, float32 (default: int8)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Force a language code (e.g. en, es). Default: auto-detect.",
    )
    parser.add_argument(
        "--beam-size", type=int, default=5, help="Beam size (default: 5)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Enable batched inference with this batch size (0 = off, try 8)",
    )
    parser.add_argument(
        "--output", default=None, help="Write plain-text transcript to this file"
    )
    parser.add_argument("--srt", default=None, help="Write SRT subtitles to this file")
    args = parser.parse_args()

    # Imported here so --help works without the (heavy) dependency loaded.
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    print(
        f"Loading model '{args.model}' on {args.device} " f"({args.compute_type})...",
        file=sys.stderr,
    )
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    transcribe_kwargs = {"beam_size": args.beam_size, "language": args.language}
    if args.batch_size > 0:
        pipeline = BatchedInferencePipeline(model=model)
        segments, info = pipeline.transcribe(
            args.audio, batch_size=args.batch_size, **transcribe_kwargs
        )
    else:
        segments, info = model.transcribe(args.audio, **transcribe_kwargs)

    print(
        f"Detected language '{info.language}' "
        f"(probability {info.language_probability:.2f})\n",
        file=sys.stderr,
    )

    text_lines = []
    srt_blocks = []
    for i, seg in enumerate(segments, start=1):
        line = seg.text.strip()
        print(f"[{seg.start:7.2f}s -> {seg.end:7.2f}s] {line}")
        text_lines.append(line)
        if args.srt:
            srt_blocks.append(
                f"{i}\n"
                f"{format_timestamp(seg.start, srt=True)} --> "
                f"{format_timestamp(seg.end, srt=True)}\n"
                f"{line}\n"
            )

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write("\n".join(text_lines) + "\n")
        print(f"\nWrote transcript to {args.output}", file=sys.stderr)

    if args.srt:
        with open(args.srt, "w", encoding="utf-8") as fh:
            fh.write("\n".join(srt_blocks))
        print(f"Wrote subtitles to {args.srt}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
