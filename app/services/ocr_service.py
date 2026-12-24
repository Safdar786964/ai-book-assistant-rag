"""Free local Urdu & English OCR service with persistent disk caching.

Uses PyMuPDF (`fitz`) to render scanned PDF pages cleanly without needing Poppler,
and extracts Urdu + English text using:
  1. Tesseract OCR (`urd+eng`) if installed with Urdu traineddata, or
  2. EasyOCR (`['ur', 'en']`, CPU mode) as a pure-Python local fallback.

Results are cached per PDF SHA-256 in `data/ocr_cache/<file_hash>.json`.
"""

from __future__ import annotations

import gc
import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app import config
from app.services.urdu_text import TextQualityReport, assess_text_quality, normalize_urdu_text


@dataclass
class OCRPageResult:
    """OCR result for a single scanned PDF page."""

    page_number: int
    text: str
    engine: str
    quality: TextQualityReport


@lru_cache(maxsize=1)
def detect_ocr_capabilities() -> dict[str, bool]:
    """Detect which free local OCR engines are available on this machine."""
    tess_bin = shutil.which("tesseract") is not None
    tess_urdu = False
    if tess_bin:
        try:
            proc = subprocess.run(
                ["tesseract", "--list-langs"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            langs = {line.strip().lower() for line in proc.stdout.splitlines()}
            tess_urdu = "urd" in langs
        except Exception:
            tess_urdu = False

    has_fitz = False
    try:
        import fitz  # noqa: F401

        has_fitz = True
    except ImportError:
        pass

    has_easyocr = False
    try:
        import easyocr  # noqa: F401

        has_easyocr = True
    except ImportError:
        pass

    return {
        "pymupdf": has_fitz,
        "tesseract": tess_bin,
        "tesseract_urdu": tess_urdu,
        "easyocr": has_easyocr,
    }


@lru_cache(maxsize=1)
def _get_easyocr_reader():
    config.apply_cpu_resource_limits(apply_torch=True)
    import easyocr

    return easyocr.Reader(["ur", "en"], gpu=False, verbose=False)


def _cache_file_path(file_hash: str, cache_dir: Path | None = None) -> Path:
    root = Path(cache_dir or config.OCR_CACHE_DIR)
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{file_hash}.json"


def load_ocr_cache_details(
    file_hash: str,
    cache_dir: Path | None = None,
) -> tuple[dict[int, str], dict[int, str]]:
    """Load `(pages, failed_pages)` dicts from `data/ocr_cache/<file_hash>.json`."""
    path = _cache_file_path(file_hash, cache_dir)
    if not path.exists():
        return {}, {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}, {}
        pages = {
            int(k): str(v)
            for k, v in (raw.get("pages") or {}).items()
            if str(v).strip()
        }
        failed = {
            int(k): str(v)
            for k, v in (raw.get("failed_pages") or {}).items()
            if str(v).strip()
        }
        return pages, failed
    except Exception:
        return {}, {}


def load_ocr_cache(file_hash: str, cache_dir: Path | None = None) -> dict[int, str]:
    """Load cached OCR page texts `{page_number: text}` for `file_hash`."""
    pages, _ = load_ocr_cache_details(file_hash, cache_dir)
    return pages


def save_ocr_cache(
    file_hash: str,
    pages: dict[int, str],
    engine: str = "easyocr",
    cache_dir: Path | None = None,
    failed_pages: dict[int, str] | None = None,
) -> None:
    """Persist OCR page texts and failed-page diagnostics to `data/ocr_cache/<file_hash>.json`."""
    path = _cache_file_path(file_hash, cache_dir)
    payload = {
        "file_hash": file_hash,
        "engine": engine,
        "pages": {str(k): v for k, v in sorted(pages.items())},
        "failed_pages": {str(k): v for k, v in sorted((failed_pages or {}).items())},
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _ocr_image_tesseract(png_bytes: bytes) -> str:
    import io

    import pytesseract
    from PIL import Image

    image = Image.open(io.BytesIO(png_bytes))
    caps = detect_ocr_capabilities()
    lang = "urd+eng" if caps["tesseract_urdu"] else "eng"
    return pytesseract.image_to_string(image, lang=lang)


def _ocr_image_easyocr(png_bytes: bytes, enhance: bool = False) -> str:
    import io

    import numpy as np
    from PIL import Image, ImageEnhance, ImageOps

    image = Image.open(io.BytesIO(png_bytes))
    if enhance:
        image = ImageOps.autocontrast(image.convert("L"))
        image = ImageEnhance.Sharpness(image).enhance(1.5).convert("RGB")
    else:
        image = image.convert("RGB")

    max_side = config.OCR_MAX_IMAGE_SIDE
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    arr = np.array(image)
    reader = _get_easyocr_reader()
    results = reader.readtext(
        arr,
        detail=0,
        paragraph=not enhance,
        batch_size=1,
    )
    sep = " " if enhance else "\n"
    return sep.join(str(line).strip() for line in results if str(line).strip())


def ocr_pdf_pages(
    pdf_path: Path,
    page_numbers: list[int],
    file_hash: str,
    dpi: int | None = None,
    cache_dir: Path | None = None,
    max_pages: int | None = None,
    progress_callback: Any | None = None,
    retry_failed: bool = False,
) -> tuple[dict[int, OCRPageResult], str]:
    """Run sequential cached local OCR on requested 1-based `page_numbers` of `pdf_path`."""
    cached_pages, cached_failed = load_ocr_cache_details(file_hash, cache_dir)
    results: dict[int, OCRPageResult] = {}

    missing_pages: list[int] = []
    for pg in page_numbers:
        if pg in cached_pages:
            cleaned = normalize_urdu_text(cached_pages[pg])
            results[pg] = OCRPageResult(
                page_number=pg,
                text=cleaned,
                engine="ocr_cache",
                quality=assess_text_quality(cleaned),
            )
        elif pg in cached_failed and not retry_failed:
            continue
        else:
            missing_pages.append(pg)

    if not missing_pages:
        return results, "Loaded from OCR cache"

    if max_pages is not None and max_pages >= 0:
        missing_pages = missing_pages[:max_pages]

    caps = detect_ocr_capabilities()
    if not caps["pymupdf"]:
        return results, "PyMuPDF not installed; cannot render scanned PDF pages for OCR."

    if caps["tesseract"] and caps["tesseract_urdu"]:
        engine = "ocr_tesseract"
    elif caps["easyocr"]:
        engine = "ocr_easyocr"
    elif caps["tesseract"]:
        engine = "ocr_tesseract_eng"
    else:
        return results, "No local OCR engine installed (install easyocr or tesseract with urd)."

    import fitz

    render_dpi = dpi or config.OCR_DPI
    doc = fitz.open(str(pdf_path))
    updated_cache = dict(cached_pages)
    updated_failed = dict(cached_failed)

    try:
        total = len(missing_pages)
        for idx, pg_num in enumerate(missing_pages, start=1):
            if pg_num < 1 or pg_num > len(doc):
                continue
            page = doc[pg_num - 1]
            # Skip truly blank pages (no images or vector drawings) so empty pages don't trigger heavy OCR.
            if not page.get_images(full=True) and not page.get_drawings():
                updated_failed[pg_num] = "Blank page (no images or vector drawings)"
                save_ocr_cache(
                    file_hash,
                    updated_cache,
                    engine=engine,
                    cache_dir=cache_dir,
                    failed_pages=updated_failed,
                )
                continue

            pix = page.get_pixmap(dpi=render_dpi)
            png_bytes = pix.tobytes("png")
            del pix

            cleaned = ""
            quality = assess_text_quality("")
            try:
                raw_text = (
                    _ocr_image_easyocr(png_bytes, enhance=False)
                    if engine == "ocr_easyocr"
                    else _ocr_image_tesseract(png_bytes)
                )
                cleaned = normalize_urdu_text(raw_text)
                quality = assess_text_quality(cleaned)

                # Retry failed or low-quality pages once with contrast/sharpened fallback.
                if (not quality.is_valid) and config.OCR_RETRY_FAILED_PAGES and engine == "ocr_easyocr":
                    retry_raw = _ocr_image_easyocr(png_bytes, enhance=True)
                    retry_cleaned = normalize_urdu_text(retry_raw)
                    retry_quality = assess_text_quality(retry_cleaned)
                    if retry_quality.is_valid or retry_quality.quality_score > quality.quality_score:
                        cleaned = retry_cleaned
                        quality = retry_quality
            except Exception as exc:
                quality = assess_text_quality("")
                updated_failed[pg_num] = f"OCR error: {exc}"
            finally:
                del png_bytes

            if quality.is_valid:
                updated_cache[pg_num] = cleaned
                updated_failed.pop(pg_num, None)
                results[pg_num] = OCRPageResult(
                    page_number=pg_num,
                    text=cleaned,
                    engine=engine,
                    quality=quality,
                )
            else:
                updated_failed.setdefault(pg_num, quality.reason or "No valid text recovered after retry")

            if idx % config.OCR_CACHE_FLUSH_EVERY == 0 or idx == total:
                save_ocr_cache(
                    file_hash,
                    updated_cache,
                    engine=engine,
                    cache_dir=cache_dir,
                    failed_pages=updated_failed,
                )
            if idx % 5 == 0:
                gc.collect()
            if progress_callback is not None:
                progress_callback(idx, total, pg_num)
            if config.OCR_PAUSE_SECONDS > 0 and idx < total:
                time.sleep(config.OCR_PAUSE_SECONDS)
    finally:
        doc.close()

    return results, (
        f"OCR completed via {engine}: {len(missing_pages)} attempted, "
        f"{len(updated_failed)} failed/empty tracked in checkpoint"
    )
