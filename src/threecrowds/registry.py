"""ModelRegistry: one canonical (brand, family) identity across Arena, Wikipedia and free text.

The registry is loaded from ``config/registry.yaml``. It answers three questions:

* which family does an Arena ``model_name`` belong to?          -> :meth:`ModelRegistry.family_of_arena`
* which Wikipedia titles make up a brand's public attention?    -> :attr:`Brand.wiki_titles`
* which families / brands are mentioned in a piece of text?     -> :meth:`ModelRegistry.find_mentions`
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import yaml

EXCLUDE_WINDOW = 60  # chars on each side of a hit that are checked against exclusion patterns


def normalize(name: str) -> str:
    """Arena name -> matching form used by ``arena_regex``.

    >>> normalize("GPT-4o (2024-05-13)")
    'gpt-4o-2024-05-13'
    """
    s = re.sub(r"[ (),]+", "-", name.strip().lower())
    return re.sub(r"-{2,}", "-", s).strip("-")


def version_key(name: str) -> str:
    """Stricter key that also folds dots, so display and slug names of one version collide.

    >>> version_key("Claude 3.5 Sonnet (20240620)") == version_key("claude-3-5-sonnet-20240620")
    True
    """
    return normalize(name).replace(".", "-")


@dataclass(frozen=True)
class Family:
    name: str
    brand: str
    arena_regex: re.Pattern
    text_patterns: tuple[re.Pattern, ...]


@dataclass
class Brand:
    name: str
    arena_org: str
    wiki_titles: list[str]
    text_patterns: tuple[re.Pattern, ...]
    exclude_patterns: tuple[re.Pattern, ...]
    families: dict[str, Family] = field(default_factory=dict)


@dataclass(frozen=True)
class Mentions:
    families: frozenset[str]
    brands: frozenset[str]

    def __bool__(self) -> bool:
        return bool(self.brands)


def _compile(patterns: Iterable[str] | None) -> tuple[re.Pattern, ...]:
    return tuple(re.compile(p) for p in (patterns or []))


class ModelRegistry:
    """Canonical model identities, loaded from YAML."""

    def __init__(self, brands: dict[str, Brand]):
        self.brands = brands
        self.families: dict[str, Family] = {
            f.name: f for b in brands.values() for f in b.families.values()
        }
        # Cheap case-insensitive pre-filter: most abstracts mention no model at all,
        # so we skip the full pattern scan unless one of these tokens is present.
        tokens = {
            "gpt", "chatgpt", "openai", "o1", "o3", "o4", "claude", "gemini", "bard", "palm",
            "gemma", "llama", "deepseek", "qwen", "qwq", "grok", "mistral", "mixtral",
            "ministral", "magistral", "glm", "kimi", "phi-", "command", "cohere", "aya",
            "minimax", "hunyuan", "nemotron", "muse", "sonnet", "opus", "haiku", "fable", "r1-distill",
        }
        self._prefilter = re.compile("|".join(map(re.escape, sorted(tokens))), re.IGNORECASE)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelRegistry":
        raw = yaml.safe_load(Path(path).read_text())["brands"]
        brands: dict[str, Brand] = {}
        for bname, b in raw.items():
            brand = Brand(
                name=bname,
                arena_org=b["arena_org"],
                wiki_titles=list(b.get("wiki") or []),
                text_patterns=_compile(b.get("arxiv")),
                exclude_patterns=_compile(b.get("arxiv_exclude")),
            )
            for fname, f in b["families"].items():
                brand.families[fname] = Family(
                    name=fname,
                    brand=bname,
                    arena_regex=re.compile(f["arena_regex"]),
                    text_patterns=_compile(f.get("arxiv")),
                )
            brands[bname] = brand
        return cls(brands)

    # ------------------------------------------------------------------ arena
    def family_of_arena(self, model_name: str, organization: str | None) -> str | None:
        """Family of an Arena model, or ``None`` if out of scope. Raises if ambiguous."""
        norm = normalize(model_name)
        hits = [
            f.name
            for b in self.brands.values() if b.arena_org == organization
            for f in b.families.values() if f.arena_regex.search(norm)
        ]
        if len(hits) > 1:
            raise ValueError(f"{model_name!r} matches several families: {hits}")
        return hits[0] if hits else None

    def brand_of(self, family: str) -> str:
        return self.families[family].brand

    # ------------------------------------------------------------------ text
    def _excluded(self, brand: Brand, text: str, start: int, end: int) -> bool:
        if not brand.exclude_patterns:
            return False
        window = text[max(0, start - EXCLUDE_WINDOW): end + EXCLUDE_WINDOW]
        return any(p.search(window) for p in brand.exclude_patterns)

    def _hit(self, brand: Brand, patterns: tuple[re.Pattern, ...], text: str) -> bool:
        for p in patterns:
            for m in p.finditer(text):
                if not self._excluded(brand, text, m.start(), m.end()):
                    return True
        return False

    def find_spans(self, text: str) -> list[tuple[int, int, str]]:
        """(start, end, label) for every non-excluded match; label = family, or brand for
        version-less hits. Used to highlight matches for the manual precision check."""
        spans = []
        for brand in self.brands.values():
            pats = [(f.name, p) for f in brand.families.values() for p in f.text_patterns]
            pats += [(brand.name, p) for p in brand.text_patterns]
            for label, p in pats:
                for m in p.finditer(text):
                    if not self._excluded(brand, text, m.start(), m.end()):
                        spans.append((m.start(), m.end(), label))
        # overlapping matches: keep the longest (a family hit beats the brand hit inside it)
        spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
        kept, last_end = [], -1
        for s in spans:
            if s[0] >= last_end:
                kept.append(s)
                last_end = s[1]
        return kept

    def find_mentions(self, text: str) -> Mentions:
        """Families and brands mentioned in ``text``.

        A family hit implies its brand. A brand can also be hit without a version
        ("we prompt Claude ..."), which counts at brand level only.
        """
        if not self._prefilter.search(text):
            return Mentions(frozenset(), frozenset())
        fams, brands = set(), set()
        for brand in self.brands.values():
            for fam in brand.families.values():
                if self._hit(brand, fam.text_patterns, text):
                    fams.add(fam.name)
                    brands.add(brand.name)
            if brand.name not in brands and self._hit(brand, brand.text_patterns, text):
                brands.add(brand.name)
        return Mentions(frozenset(fams), frozenset(brands))
