"""Urdu/English text normalization, RTL repair, language detection, and quality scoring."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

LanguageCode = Literal["ur", "en", "mixed", "unknown"]

_URDU_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_CHAR_RE = re.compile(r"[a-zA-Z]")
_PRES_FORM_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_RTL_RUN_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF\u200c\u200d"
    r"0-9\u0660-\u0669\u06F0-\u06F9\s\u060C\u061B\u061F\u06D4\.\-،؛؟]+"
)

# Arabic Presentation Forms-B (U+FE80..U+FEFC) positional cues:
# Many legacy PDFs emit presentation forms visually LTR (Final on left, Initial on right).
_PRES_FINAL_OR_MEDIAL_CHARS = set(
    "\ufe82\ufe84\ufe86\ufe88\ufe8a\ufe8c\ufe8e\ufe90\ufe92\ufe94\ufe96\ufe98"
    "\ufe9a\ufe9c\ufe9e\ufea0\ufea2\ufea4\ufea6\ufea8\ufeaa\ufeac\ufeae\ufeb0"
    "\ufeb2\ufeb4\ufeb6\ufeb8\ufeba\ufebc\ufebe\ufec0\ufec2\ufec4\ufec6\ufec8"
    "\ufeca\ufecc\ufece\ufed0\ufed2\ufed4\ufed6\ufed8\ufeda\ufedc\ufede\ufee0"
    "\ufee2\ufee4\ufee6\ufee8\ufeea\ufeec\ufeee\ufef0\ufef2\ufef4"
)
_PRES_INITIAL_CHARS = set(
    "\ufe8b\ufe91\ufe97\ufe9b\ufe9f\ufea3\ufea7\ufeb3\ufeb7\ufebb\ufebf\ufec3"
    "\ufec7\ufecb\ufecf\ufed3\ufed7\ufedb\ufedf\ufee3\ufee7\ufeeb\ufef3"
)


@dataclass
class TextQualityReport:
    """Quality diagnostics for extracted PDF/OCR text."""

    char_count: int
    word_count: int
    urdu_chars: int
    english_chars: int
    garbled_chars: int
    language: LanguageCode
    quality_score: float
    is_valid: bool
    reason: str


def _looks_visually_reversed_pres_run(raw_run: str) -> bool:
    """Detect whether a presentation-form RTL run is stored in visual LTR order."""
    tokens = raw_run.split()
    reversed_votes = 0
    checked = 0
    for tok in tokens:
        chars = [c for c in tok if _PRES_FORM_RE.match(c)]
        if len(chars) < 2:
            continue
        checked += 1
        # In logical order, Initial is first (index 0) and Final is last (index -1).
        # In visual LTR order, Final appears at index 0 and Initial at index -1.
        if chars[0] in _PRES_FINAL_OR_MEDIAL_CHARS and chars[-1] in _PRES_INITIAL_CHARS:
            reversed_votes += 1
        elif chars[0] in _PRES_FINAL_OR_MEDIAL_CHARS and chars[-1] not in _PRES_FINAL_OR_MEDIAL_CHARS:
            reversed_votes += 1
    return checked > 0 and (reversed_votes / checked) >= 0.4


def normalize_urdu_text(text: str) -> str:
    """Normalize presentation forms, repair reversed visual RTL runs, and clean spacing."""
    if not text:
        return ""

    # 1. Inspect presentation-form RTL runs before NFKC folds positional forms away.
    def _repair_pres_run(match: re.Match[str]) -> str:
        segment = match.group(0)
        if _PRES_FORM_RE.search(segment) and _looks_visually_reversed_pres_run(segment):
            # Reverse character order inside visually-LTR RTL segment to restore logical RTL.
            stripped = segment.strip()
            leading = segment[: len(segment) - len(segment.lstrip())]
            trailing = segment[len(segment.rstrip()) :]
            return leading + stripped[::-1] + trailing
        return segment

    repaired = _RTL_RUN_RE.sub(_repair_pres_run, text)

    # 2. NFKC folds Arabic Presentation Forms-A/B into canonical Unicode Urdu/Arabic letters.
    normalized = unicodedata.normalize("NFKC", repaired)

    # 3. Clean common PDF extraction clutter while preserving paragraph breaks.
    normalized = normalized.replace("\u200f", "").replace("\u200e", "").replace("\ufeff", "")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def normalize_urdu_for_search(text: str) -> str:
    """Normalize Urdu/Arabic letter variants and strip diacritics for BM25 & matching."""
    cleaned = normalize_urdu_text(text).lower()
    cleaned = _DIACRITICS_RE.sub("", cleaned)
    replacements = {
        "ي": "ی",
        "ى": "ی",
        "ئ": "ی",
        "ك": "ک",
        "ھ": "ہ",
        "ه": "ہ",
        "ة": "ہ",
        "ۂ": "ہ",
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ؤ": "و",
        "\u200c": "",
        "\u200d": "",
    }
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned


def detect_text_language(text: str) -> LanguageCode:
    """Classify text as Urdu (`ur`), English (`en`), `mixed`, or `unknown`."""
    if not text or not text.strip():
        return "unknown"
    urdu_count = len(_URDU_CHAR_RE.findall(text))
    latin_count = len(_LATIN_CHAR_RE.findall(text))
    total = urdu_count + latin_count
    if total < 5:
        if urdu_count > latin_count:
            return "ur"
        if latin_count > 0:
            return "en"
        return "unknown"

    urdu_ratio = urdu_count / total
    latin_ratio = latin_count / total
    if urdu_ratio >= 0.65:
        return "ur"
    if latin_ratio >= 0.65:
        return "en"
    return "mixed"


_COMMON_LOGICAL_URDU_WORDS = frozenset(
    {
        "کی", "کے", "کا", "کو", "میں", "سے", "ہے", "ہیں", "اور", "جو",
        "وہ", "یہ", "پر", "نہیں", "تو", "بھی", "کر", "ہو", "اس", "ان",
        "مرشد", "کامل", "اللہ", "فقر", "فقیر", "نور", "الہدی", "سلطان",
        "باہو", "دل", "عشق", "ذکر", "اسم", "میرے", "وچ", "دی",
    }
)


def logical_urdu_word_hits(text: str) -> int:
    """Count recognizable logical Urdu words to prefer unreversed extraction."""
    if not text:
        return 0
    tokens = normalize_urdu_for_search(text).split()
    return sum(1 for tok in tokens if tok in _COMMON_LOGICAL_URDU_WORDS)


def assess_text_quality(text: str, min_chars: int = 8) -> TextQualityReport:
    """Evaluate extracted text quality to reject empty or heavily corrupted pages/chunks."""
    cleaned = (text or "").strip()
    char_count = len(cleaned)
    words = [w for w in cleaned.split() if w]
    word_count = len(words)
    urdu_chars = len(_URDU_CHAR_RE.findall(cleaned))
    english_chars = len(_LATIN_CHAR_RE.findall(cleaned))
    garbled_chars = cleaned.count("\ufffd") + len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", cleaned))
    language = detect_text_language(cleaned)

    if char_count < min_chars or word_count < 2:
        return TextQualityReport(
            char_count=char_count,
            word_count=word_count,
            urdu_chars=urdu_chars,
            english_chars=english_chars,
            garbled_chars=garbled_chars,
            language=language,
            quality_score=0.0,
            is_valid=False,
            reason="Too little extractable text (likely blank or scanned page).",
        )

    meaningful = urdu_chars + english_chars
    meaningful_ratio = meaningful / max(1, char_count)
    garbled_ratio = garbled_chars / max(1, char_count)

    # Detect fragmented single-letter extraction (e.g. "چ ن ب ے" throughout page).
    single_letter_tokens = sum(1 for w in words if len(w) == 1 and _URDU_CHAR_RE.match(w))
    fragment_ratio = single_letter_tokens / max(1, word_count)

    score = 1.0
    if meaningful_ratio < 0.35:
        score -= 0.45
    if garbled_ratio > 0.05:
        score -= 0.4
    if fragment_ratio > 0.35:
        score -= 0.35
    score = round(max(0.0, min(1.0, score)), 3)

    is_valid = score >= 0.35 and meaningful >= 10
    reason = "Clean text" if is_valid else (
        f"Low quality extraction (meaningful={meaningful_ratio:.2f}, "
        f"garbled={garbled_ratio:.2f}, fragment={fragment_ratio:.2f})"
    )

    return TextQualityReport(
        char_count=char_count,
        word_count=word_count,
        urdu_chars=urdu_chars,
        english_chars=english_chars,
        garbled_chars=garbled_chars,
        language=language,
        quality_score=score,
        is_valid=is_valid,
        reason=reason,
    )
