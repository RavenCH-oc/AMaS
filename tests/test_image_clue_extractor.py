"""Fixture-only image-clue tests; no Qwen or Discord request is made."""

import unittest

from services.image_input import ImageInput
from services.search.image_clue_extractor import FakeImageClueExtractor
from services.search.models import (
    ImageClueExtractionRequest,
    ImageClueExtractionResult,
    ImageClueExtractionStatus,
    ImageSearchClue,
)


def image(filename: str) -> ImageInput:
    return ImageInput(
        filename=filename,
        media_type="image/jpeg",
        data=b"\xff\xd8\xfffixture",
        source_message_id=1,
        source_author_id=2,
        source_attachment_id=3,
    )


class FakeImageClueExtractorTests(unittest.IsolatedAsyncioTestCase):
    async def test_fixture_returns_direct_visible_evidence_only(self) -> None:
        expected = ImageClueExtractionResult(
            ImageClueExtractionStatus.SUFFICIENT,
            (ImageSearchClue("model_number", "ExamplePhone X2", "high", 0, True),),
            ("ExamplePhone X2 release date",),
            "Visible model number.",
        )
        extractor = FakeImageClueExtractor({"fixture.jpg": expected})
        result = await extractor.extract(ImageClueExtractionRequest((image("fixture.jpg"),), 2000))
        self.assertEqual(result, expected)
        self.assertTrue(result.clues[0].directly_visible)

    async def test_unknown_fixture_is_insufficient_without_network_fallback(self) -> None:
        extractor = FakeImageClueExtractor()
        result = await extractor.extract(ImageClueExtractionRequest((image("unknown.jpg"),), 2000))
        self.assertEqual(result.status, ImageClueExtractionStatus.INSUFFICIENT)
        self.assertEqual(result.clues, ())
        self.assertFalse(hasattr(extractor, "client"))


if __name__ == "__main__":
    unittest.main()
