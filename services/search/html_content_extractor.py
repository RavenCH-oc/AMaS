"""Static HTML/text extraction without a browser, scripts, or subresources."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag

from .page_models import ExtractedTextBlock


_DROP_TAGS = {
    "script", "style", "noscript", "template", "iframe", "object", "embed",
    "canvas", "svg", "form", "input", "button", "nav", "footer", "aside",
}
_BLOCK_TAGS = {"h1", "h2", "h3", "h4", "p", "li", "pre", "code", "blockquote", "table"}
_SPACE = re.compile(r"[ \t\r\f\v]+")
_NEWLINES = re.compile(r"\n{3,}")


@dataclass(frozen=True, slots=True)
class HtmlExtractionResult:
    title: str
    text: str
    headings: tuple[str, ...]
    blocks: tuple[ExtractedTextBlock, ...]
    extraction_method: str
    warnings: tuple[str, ...]


class HtmlContentExtractor:
    def __init__(self, *, max_characters: int) -> None:
        if type(max_characters) is not int or max_characters <= 0:
            raise ValueError("max_characters must be positive.")
        self._max_characters = max_characters

    def extract_html(self, html: str) -> HtmlExtractionResult:
        soup = BeautifulSoup(html, "html.parser")
        title = _clean(soup.title.get_text(" ", strip=True)) if soup.title else "Untitled page"
        for element in tuple(soup.find_all(_DROP_TAGS)):
            element.decompose()
        for element in tuple(soup.find_all(True)):
            if _hidden(element) or _looks_like_cookie_or_navigation(element):
                element.decompose()
        container, method = _choose_container(soup)
        blocks, headings = _collect_blocks(container)
        text = "\n\n".join(block.text for block in blocks)
        warnings: list[str] = []
        if len(text) > self._max_characters:
            text = text[:self._max_characters].rstrip()
            blocks = _trim_blocks(blocks, self._max_characters)
            warnings.append("extracted_character_limit_reached")
        if not text.strip():
            return HtmlExtractionResult(title, "", (), (), method, ("empty_extraction",))
        return HtmlExtractionResult(title, text, tuple(headings), tuple(blocks), method, tuple(warnings))

    def extract_plain_text(self, text: str) -> HtmlExtractionResult:
        normalized = _clean(text)
        if len(normalized) > self._max_characters:
            normalized = normalized[:self._max_characters].rstrip()
            warnings = ("extracted_character_limit_reached",)
        else:
            warnings = ()
        blocks = tuple(
            ExtractedTextBlock(chunk, ())
            for chunk in (part.strip() for part in normalized.split("\n\n"))
            if chunk
        )
        return HtmlExtractionResult(
            "Untitled page", "\n\n".join(block.text for block in blocks), (), blocks,
            "plain_text", warnings if blocks else (*warnings, "empty_extraction"),
        )


def _choose_container(soup: BeautifulSoup) -> tuple[Tag, str]:
    for name, method in (("article", "article"), ("main", "main")):
        element = soup.find(name)
        if isinstance(element, Tag) and len(element.get_text(" ", strip=True)) >= 40:
            return element, method
    body = soup.body
    return (body if isinstance(body, Tag) else soup), "body_fallback"


def _collect_blocks(container: Tag) -> tuple[list[ExtractedTextBlock], list[str]]:
    blocks: list[ExtractedTextBlock] = []
    headings: list[str] = []
    heading_stack: list[str] = []
    seen: set[str] = set()
    for element in container.find_all(_BLOCK_TAGS):
        if any(parent.name in _DROP_TAGS for parent in element.parents if isinstance(parent, Tag)):
            continue
        text = _clean(element.get_text(" ", strip=True))
        if not text:
            continue
        if element.name in {"h1", "h2", "h3", "h4"}:
            level = int(element.name[1])
            heading_stack = heading_stack[: level - 1]
            heading_stack.append(text)
            headings.append(text)
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        blocks.append(ExtractedTextBlock(text, tuple(heading_stack)))
    if not blocks:
        fallback = _clean(container.get_text("\n", strip=True))
        if fallback:
            blocks.append(ExtractedTextBlock(fallback, ()))
    return blocks, headings


def _hidden(element: Tag) -> bool:
    attrs = _safe_attributes(element)
    if "hidden" in attrs or _attribute_text(attrs, "aria-hidden").casefold() == "true":
        return True
    if _attribute_text(attrs, "type").casefold() == "hidden":
        return True
    style = _attribute_text(attrs, "style").casefold().replace(" ", "")
    return "display:none" in style or "visibility:hidden" in style


def _looks_like_cookie_or_navigation(element: Tag) -> bool:
    attrs = _safe_attributes(element)
    marker = " ".join(
        _attribute_text(attrs, name) for name in ("id", "class", "role")
    ).casefold()
    return any(token in marker for token in ("cookie", "consent", "breadcrumb", "navigation", "advert"))


def _safe_attributes(element: Tag) -> Mapping[str, object]:
    """Treat malformed BeautifulSoup attribute containers as empty metadata."""
    attrs = getattr(element, "attrs", None)
    return attrs if isinstance(attrs, Mapping) else {}


def _attribute_text(attrs: Mapping[str, object], name: str) -> str:
    value = attrs.get(name, "")
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " ".join(item for item in value if isinstance(item, str))
    return ""


def _clean(value: str) -> str:
    value = _SPACE.sub(" ", value)
    value = _NEWLINES.sub("\n\n", value)
    return value.strip()


def _trim_blocks(blocks: list[ExtractedTextBlock], maximum: int) -> list[ExtractedTextBlock]:
    result: list[ExtractedTextBlock] = []
    used = 0
    for block in blocks:
        remaining = maximum - used
        if remaining <= 0:
            break
        text = block.text[:remaining].rstrip()
        if text:
            result.append(ExtractedTextBlock(text, block.heading_path))
            used += len(text) + 2
    return result
