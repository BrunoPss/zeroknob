"""Prompts and minimal pairs, built from the axes and templates in the config.

Each axis has descriptor words for its "plus" and "minus" poles, split into DEV (tuning),
TEST (results) and TEST2 (a second set of words, for the replication of the TEST results).
A prompt is one word in one template: "a bright synth sound". A minimal pair is
a plus prompt and a minus prompt with the same template: every plus word × every minus word,
so TEST and TEST2 have 5 × 5 words × 5 templates = 125 pairs per axis each.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product

from zeroknob.config import load_config


@dataclass(frozen=True)
class Prompt:
    text: str
    axis: str
    pole: str      # "plus" or "minus"
    word: str
    template: int  # index into the config's templates
    split: str     # "dev", "test" or "test2"


def with_article(text: str) -> str:
    """'a airy synth sound' → 'an airy synth sound'."""
    return re.sub(r"^a (?=[aeiou])", "an ", text)


def prompts(split: str, templates: list[str] | None = None) -> list[Prompt]:
    """All prompts of a split, optionally with only some of the templates."""
    cfg = load_config()
    out = []
    for axis, spec in cfg["axes"].items():
        for pole in ("plus", "minus"):
            for word, (t, tpl) in product(spec[pole][split], enumerate(cfg["templates"])):
                if templates is None or tpl in templates:
                    out.append(Prompt(with_article(tpl.format(word)), axis, pole, word, t, split))
    return out


def minimal_pairs(items: list[Prompt]) -> list[tuple[int, int]]:
    """(plus index, minus index) into ``items`` for every pair with the same axis and template."""
    pairs = []
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            if (a.pole, b.pole) == ("plus", "minus") and (a.axis, a.template) == (b.axis,
                                                                                 b.template):
                pairs.append((i, j))
    return pairs
