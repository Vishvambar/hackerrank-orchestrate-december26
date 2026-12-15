"""One-time multimodal creative indexer for dataset/ads.sqlite with media-level deduplication."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

def _resolve_roots() -> tuple[Path, Path]:
    here = Path(__file__).resolve()
    code_dir = here.parents[1]
    for base in (code_dir, code_dir.parent, Path.cwd()):
        if (base / "dataset").exists():
            return base, code_dir
    return code_dir.parent, code_dir


REPO_ROOT, CODE_DIR = _resolve_roots()
DATASET_DIR = REPO_ROOT / "dataset"
DEFAULT_OUTPUT_PATH = CODE_DIR / "cache" / "creative_index.json"
DEFAULT_MEDIA_CACHE_PATH = CODE_DIR / "cache" / "media_cache.json"
DEFAULT_USAGE_PATH = CODE_DIR / "cache" / "indexer_usage.json"


class VideoSegment(BaseModel):
    start: str = Field(description="Start timestamp in MM:SS format.")
    end: str = Field(description="End timestamp in MM:SS format.")
    visual: str = Field(description="Concrete visual action, UI, objects, and on-screen text.")
    audio_or_captions: str = Field(description="Spoken words, sound cues, or captions.")


class MeasuredSegment(BaseModel):
    start: str = Field(description="Start timestamp in MM:SS format.")
    end: str = Field(description="End timestamp in MM:SS format.")
    start_ms: int = Field(description="Exact start timestamp in milliseconds.")
    end_ms: int = Field(description="Exact end timestamp in milliseconds.")
    visual: str = Field(description="Exact visual content shown in this measured window.")
    audio_or_captions: str = Field(description="Exact spoken audio or captions in this measured window.")


class DetectedLanguages(BaseModel):
    audio: str | None = Field(default=None, description="Detected spoken/audio language, or null if silent/none.")
    on_screen_text: str | None = Field(default=None, description="Detected language of on-screen/on-image text, or null if none.")


class CreativeProfile(BaseModel):
    ad_id: str
    campaign_id: str
    brand: str
    ad_source: str
    media_type: Literal["text_only", "image", "carousel", "video"]
    media_paths: list[str]
    visual_summary: str = Field(
        description=(
            "Concrete objects, people, product SKU/angles, UI screens, "
            "setting/background, and exact on-image/on-screen text overlays."
        )
    )
    opening_hook: str = Field(
        description="What appears visually and audibly in the first 3-5 seconds (or Slide 1 of a carousel)."
    )
    product_demo_timing: str = Field(
        description="Exact timestamp (MM:SS) or slide when the core product/UI/instruction first appears."
    )
    on_screen_text_verbatim: list[str] = Field(
        default_factory=list,
        description="Exact strings visible on screen, image overlays, or UI headers.",
    )
    detected_languages: DetectedLanguages = Field(default_factory=DetectedLanguages)
    slide_breakdown: list[str] = Field(
        default_factory=list,
        description="Ordered per-slide descriptions for carousel ads; [] otherwise.",
    )
    measured_segments: list[MeasuredSegment] = Field(
        default_factory=list,
        description="Detailed breakdown for each requested measured [start_ms, end_ms] window; [] if none.",
    )
    video_timeline: list[VideoSegment] = Field(
        default_factory=list,
        description=(
            "Full chronological MM:SS-MM:SS breakdown covering opening hook, "
            "product/demo appearance, instructions/cues, and CTA; [] for non-videos."
        ),
    )
    copy_and_cta_analysis: str = Field(
        description="Headline/body claims, language, and exact CTA wording."
    )


def _ms_to_mmss(ms: int) -> str:
    total_sec = max(0, int(round(ms / 1000.0)))
    return f"{total_sec // 60:02d}:{total_sec % 60:02d}"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _classify_media(ad: dict[str, Any]) -> tuple[Literal["text_only", "image", "carousel", "video"], list[str]]:
    raw = (ad.get("media_path") or "").strip()
    if not raw:
        return "text_only", []
    paths = [p.strip() for p in raw.split("\n") if p.strip()]
    if len(paths) > 1:
        return "carousel", paths
    if paths[0].lower().endswith(".mp4"):
        return "video", paths
    return "image", paths


def _media_cache_key(media_paths: list[str]) -> str:
    return "|".join(media_paths)


def _load_ads_and_video_windows(
    dataset_dir: Path,
) -> tuple[list[dict[str, Any]], dict[tuple[str, ...], list[tuple[int, int]]]]:
    """Load all ads and map each tuple(media_paths) to all distinct measured video_segment_metrics windows."""
    ads_conn = sqlite3.connect(f"file:{dataset_dir / 'ads.sqlite'}?mode=ro", uri=True)
    ads_conn.row_factory = sqlite3.Row
    ads = [dict(r) for r in ads_conn.execute("SELECT * FROM ads ORDER BY ad_id").fetchall()]
    ads_conn.close()

    ad_to_media_tuple: dict[str, tuple[str, ...]] = {}
    for ad in ads:
        _, mpaths = _classify_media(ad)
        if mpaths:
            ad_to_media_tuple[ad["ad_id"]] = tuple(mpaths)

    deliv_conn = sqlite3.connect(f"file:{dataset_dir / 'delivery_report.sqlite'}?mode=ro", uri=True)
    deliv_conn.row_factory = sqlite3.Row
    deliv_to_ad = {
        r["delivery_id"]: r["ad_id"]
        for r in deliv_conn.execute("SELECT delivery_id, ad_id FROM delivery_report").fetchall()
    }
    deliv_conn.close()

    seg_conn = sqlite3.connect(f"file:{dataset_dir / 'video_segment_metrics.sqlite'}?mode=ro", uri=True)
    seg_conn.row_factory = sqlite3.Row
    windows_by_media: dict[tuple[str, ...], set[tuple[int, int]]] = defaultdict(set)
    for r in seg_conn.execute("SELECT delivery_id, segment_start_ms, segment_end_ms FROM video_segment_metrics").fetchall():
        ad_id = deliv_to_ad.get(r["delivery_id"])
        mtuple = ad_to_media_tuple.get(ad_id) if ad_id else None
        if mtuple:
            windows_by_media[mtuple].add((int(r["segment_start_ms"]), int(r["segment_end_ms"])))
    seg_conn.close()

    return ads, {k: sorted(v) for k, v in windows_by_media.items()}


def _order_ads_diverse_first(ads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Place one image, one carousel, and one video first so --limit 3 tests all modalities."""
    first_by_type: dict[str, dict[str, Any]] = {}
    for ad in ads:
        mtype, _ = _classify_media(ad)
        if mtype in ("image", "carousel", "video") and mtype not in first_by_type:
            first_by_type[mtype] = ad
        if len(first_by_type) == 3:
            break
    priority = [first_by_type[t] for t in ("image", "carousel", "video") if t in first_by_type]
    priority_ids = {a["ad_id"] for a in priority}
    return priority + [a for a in ads if a["ad_id"] not in priority_ids]


def _format_copy_and_cta(ad: dict[str, Any]) -> str:
    return f"Copy: {ad.get('ad_copy') or '(none)'} | CTA: {ad.get('cta') or '(none)'}"


def _build_prompt(ad: dict[str, Any], media_type: str, windows: list[tuple[int, int]]) -> str:
    lines = [
        "Analyze this advertisement creative objectively and concretely for a marketing audit.",
        f"Ad ID: {ad['ad_id']} | Brand: {ad['brand']} | Source: {ad['ad_source']} | Media Type: {media_type}",
        f"Ad Copy: {ad.get('ad_copy') or '(none)'}",
        f"CTA: {ad.get('cta') or '(none)'}",
        "",
        "Instructions:",
        "- visual_summary: Describe concrete objects, people, product SKUs/angles, UI screens, setting/background, and on-image/on-screen text overlays.",
        "- opening_hook: Describe what appears visually and audibly in the first 3-5 seconds (or Slide 1 of a carousel).",
        "- product_demo_timing: State the exact MM:SS timestamp (or slide number) when the core product, UI, or instruction first appears.",
        "- on_screen_text_verbatim: List every exact string visible on screen, in image overlays, or in UI headers.",
        "- detected_languages: Set audio and on_screen_text languages (or null if none/silent).",
        "- copy_and_cta_analysis: Summarize headline/body claims, language, and exact CTA wording.",
    ]
    if media_type == "carousel":
        lines.append("- slide_breakdown: Provide one clear, ordered description per slide (Slide 1, Slide 2, ...), including exact text on each slide.")
        lines.append("- measured_segments: Return [].")
        lines.append("- video_timeline: Return [].")
    elif media_type == "video":
        lines.append("- slide_breakdown: Return [].")
        lines.append("- video_timeline: Break down the full video chronologically in MM:SS-MM:SS segments covering opening hook, product/demo appearance, instructions/cues, and CTA.")
        if windows:
            win_lines = [
                f"  * { _ms_to_mmss(s) }-{ _ms_to_mmss(e) } (start_ms={s}, end_ms={e})"
                for s, e in windows
            ]
            lines.append("- measured_segments: Populate one entry for EACH of these exact measured windows, preserving start, end, start_ms, and end_ms:")
            lines.extend(win_lines)
        else:
            lines.append("- measured_segments: Return [].")
    else:
        lines.append("- slide_breakdown: Return [].")
        lines.append("- measured_segments: Return [].")
        lines.append("- video_timeline: Return [].")
    return "\n".join(lines)


def _call_with_backoff(fn: Any, max_retries: int = 5, base_delay: float = 5.0) -> Any:
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except genai_errors.APIError as exc:
            is_rate_limit = getattr(exc, "code", None) in (429, 503) or "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)
            if not is_rate_limit or attempt == max_retries:
                raise
            sleep_s = base_delay * (2 ** attempt)
            print(f"  [backoff] API error ({exc}); retrying in {sleep_s:.1f}s...", file=sys.stderr)
            time.sleep(sleep_s)
        except Exception as exc:
            if "429" not in str(exc) and "RESOURCE_EXHAUSTED" not in str(exc):
                raise
            if attempt == max_retries:
                raise
            sleep_s = base_delay * (2 ** attempt)
            print(f"  [backoff] Rate limit ({exc}); retrying in {sleep_s:.1f}s...", file=sys.stderr)
            time.sleep(sleep_s)


def _analyze_media_ad(
    client: genai.Client,
    model: str,
    ad: dict[str, Any],
    media_type: Literal["image", "carousel", "video"],
    media_paths: list[str],
    windows: list[tuple[int, int]],
    dataset_dir: Path,
) -> tuple[CreativeProfile, int, int]:
    prompt_text = _build_prompt(ad, media_type, windows)
    contents: list[Any] = [prompt_text]
    uploaded_file = None

    try:
        if media_type in ("image", "carousel"):
            for idx, rel in enumerate(media_paths, start=1):
                img_path = dataset_dir / rel
                if media_type == "carousel":
                    contents.append(f"Slide {idx}:")
                contents.append(
                    types.Part.from_bytes(
                        data=img_path.read_bytes(),
                        mime_type="image/jpeg",
                    )
                )
        elif media_type == "video":
            vid_path = dataset_dir / media_paths[0]
            uploaded_file = _call_with_backoff(lambda: client.files.upload(file=str(vid_path)))
            deadline = time.time() + 120.0
            while getattr(uploaded_file.state, "name", str(uploaded_file.state)) == "PROCESSING":
                if time.time() > deadline:
                    raise TimeoutError(f"Timed out waiting for Gemini File API processing on {vid_path.name}")
                time.sleep(2.0)
                uploaded_file = client.files.get(name=uploaded_file.name)
            state_name = getattr(uploaded_file.state, "name", str(uploaded_file.state))
            if state_name != "ACTIVE":
                raise RuntimeError(f"File upload failed for {vid_path.name} with state={state_name}")
            contents.append(uploaded_file)

        config_kwargs: dict[str, Any] = {
            "temperature": 0.0,
            "response_mime_type": "application/json",
            "response_schema": CreativeProfile,
        }
        if media_type == "video":
            config_kwargs["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_LOW

        response = _call_with_backoff(
            lambda: client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        )
    finally:
        if uploaded_file is not None:
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception:
                pass

    usage = getattr(response, "usage_metadata", None)
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    extracted = CreativeProfile.model_validate_json(response.text)
    return extracted, in_tok, out_tok


def _assemble_profile(
    ad: dict[str, Any],
    media_type: Literal["text_only", "image", "carousel", "video"],
    media_paths: list[str],
    media_extracted: dict[str, Any],
) -> dict[str, Any]:
    """Attach ad-specific metadata and copy/CTA to a deduplicated media extraction."""
    profile = CreativeProfile(
        ad_id=ad["ad_id"],
        campaign_id=ad["campaign_id"],
        brand=ad["brand"],
        ad_source=ad["ad_source"],
        media_type=media_type,
        media_paths=media_paths,
        visual_summary=media_extracted["visual_summary"],
        opening_hook=media_extracted["opening_hook"],
        product_demo_timing=media_extracted["product_demo_timing"],
        on_screen_text_verbatim=media_extracted.get("on_screen_text_verbatim", []),
        detected_languages=DetectedLanguages.model_validate(media_extracted.get("detected_languages") or {}),
        slide_breakdown=media_extracted.get("slide_breakdown", []),
        measured_segments=[
            MeasuredSegment.model_validate(seg) for seg in media_extracted.get("measured_segments", [])
        ],
        video_timeline=[
            VideoSegment.model_validate(seg) for seg in media_extracted.get("video_timeline", [])
        ],
        copy_and_cta_analysis=_format_copy_and_cta(ad),
    )
    return profile.model_dump()


def main() -> None:
    load_dotenv(REPO_ROOT / ".env", override=False)

    parser = argparse.ArgumentParser(description="One-time multimodal creative indexer.")
    parser.add_argument("--limit", type=int, default=None, help="Max number of API-backed media extractions in this run.")
    parser.add_argument("--delay", type=float, default=4.5, help="Seconds to sleep between Gemini API calls.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output JSON cache path.")
    parser.add_argument("--media-cache", type=Path, default=DEFAULT_MEDIA_CACHE_PATH, help="Deduplicated media extraction cache.")
    parser.add_argument("--usage-output", type=Path, default=DEFAULT_USAGE_PATH, help="Token usage JSON output path.")
    parser.add_argument("--model", type=str, default=os.environ.get("INDEXER_MODEL", "gemini-2.5-flash"))
    parser.add_argument("--ad-id", type=str, default=None, help="Optional single ad_id to index.")
    parser.add_argument("--force", action="store_true", help="Re-index target ad(s) and their media even if cached.")
    args = parser.parse_args()

    output_path = args.output if args.output.is_absolute() else (REPO_ROOT / args.output)
    media_cache_path = args.media_cache if args.media_cache.is_absolute() else (REPO_ROOT / args.media_cache)
    usage_path = args.usage_output if args.usage_output.is_absolute() else (REPO_ROOT / args.usage_output)

    existing_index: dict[str, Any] = {}
    if output_path.exists():
        existing_index = json.loads(output_path.read_text(encoding="utf-8"))

    media_cache: dict[str, Any] = {}
    if media_cache_path.exists():
        media_cache = json.loads(media_cache_path.read_text(encoding="utf-8"))

    usage_data: dict[str, Any] = {
        "model": args.model,
        "api_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    if usage_path.exists():
        loaded_usage = json.loads(usage_path.read_text(encoding="utf-8"))
        usage_data.update(loaded_usage)
        usage_data["model"] = args.model

    ads, windows_by_media = _load_ads_and_video_windows(DATASET_DIR)
    ordered_ads = _order_ads_diverse_first(ads)

    if args.ad_id:
        ordered_ads = [a for a in ordered_ads if a["ad_id"] == args.ad_id]
        if not ordered_ads:
            raise ValueError(f"Unknown ad_id: {args.ad_id}")

    # Pass 1: handle text-only ads & any ads whose media_paths are already in media_cache (0 API calls)
    pending_ads: list[dict[str, Any]] = []
    for ad in ordered_ads:
        ad_id = ad["ad_id"]
        mtype, mpaths = _classify_media(ad)
        if not args.force and ad_id in existing_index:
            continue
        if mtype == "text_only":
            profile = CreativeProfile(
                ad_id=ad_id,
                campaign_id=ad["campaign_id"],
                brand=ad["brand"],
                ad_source=ad["ad_source"],
                media_type="text_only",
                media_paths=[],
                visual_summary="Text-only ad with no attached image or video media.",
                opening_hook=ad.get("ad_copy") or "(none)",
                product_demo_timing="N/A (text-only)",
                on_screen_text_verbatim=[],
                detected_languages=DetectedLanguages(audio=None, on_screen_text=None),
                slide_breakdown=[],
                measured_segments=[],
                video_timeline=[],
                copy_and_cta_analysis=_format_copy_and_cta(ad),
            )
            existing_index[ad_id] = profile.model_dump()
            _atomic_write_json(output_path, existing_index)
            continue

        mkey = _media_cache_key(mpaths)
        if not args.force and mkey in media_cache:
            existing_index[ad_id] = _assemble_profile(ad, mtype, mpaths, media_cache[mkey])
            _atomic_write_json(output_path, existing_index)
            continue

        pending_ads.append(ad)

    if not pending_ads:
        print(f"No pending API calls. Total cached: {len(existing_index)}/{len(ads)}")
        _atomic_write_json(usage_path, usage_data)
        return

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Set it in .env or environment variables.")

    client = genai.Client(api_key=api_key)

    api_calls_this_run = 0
    for ad in pending_ads:
        ad_id = ad["ad_id"]
        mtype, mpaths = _classify_media(ad)
        mkey = _media_cache_key(mpaths)

        # Deduplicate within the same run if another ad shared the same media_paths
        if not args.force and mkey in media_cache:
            existing_index[ad_id] = _assemble_profile(ad, mtype, mpaths, media_cache[mkey])
            _atomic_write_json(output_path, existing_index)
            continue

        if args.limit is not None and api_calls_this_run >= args.limit:
            break

        if api_calls_this_run > 0 and args.delay > 0:
            time.sleep(args.delay)

        windows = windows_by_media.get(tuple(mpaths), [])
        print(
            f"[API {api_calls_this_run + 1}] Indexing {ad_id} ({mtype}, {len(mpaths)} file(s), "
            f"{len(windows)} measured window(s))..."
        )
        extracted, in_tok, out_tok = _analyze_media_ad(
            client=client,
            model=args.model,
            ad=ad,
            media_type=mtype,  # type: ignore[arg-type]
            media_paths=mpaths,
            windows=windows,
            dataset_dir=DATASET_DIR,
        )

        extracted_dict = extracted.model_dump()
        media_cache[mkey] = extracted_dict
        _atomic_write_json(media_cache_path, media_cache)

        existing_index[ad_id] = _assemble_profile(ad, mtype, mpaths, extracted_dict)
        _atomic_write_json(output_path, existing_index)

        api_calls_this_run += 1
        usage_data["api_calls"] += 1
        usage_data["input_tokens"] += in_tok
        usage_data["output_tokens"] += out_tok
        _atomic_write_json(usage_path, usage_data)

    print(
        f"Done. API calls this run={api_calls_this_run}. Cached {len(existing_index)}/{len(ads)} ads in {output_path}. "
        f"Total usage: calls={usage_data['api_calls']}, in={usage_data['input_tokens']}, out={usage_data['output_tokens']}."
    )


if __name__ == "__main__":
    main()
