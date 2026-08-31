"""Validation tests for immutable, credential-free Phase 17A search values."""

import unittest
from datetime import datetime, timezone

from services.search.models import (
    SearchQuery,
    SearchResultItem,
)


class SearchModelTests(unittest.TestCase):
    def test_http_and_https_urls_are_accepted_without_credentials(self) -> None:
        item = SearchResultItem(
            "r1", "Title", "https://example.test/page", "snippet", "example.test",
            None, datetime.now(timezone.utc), 1, "official", "fake_search",
        )
        self.assertEqual(item.source_domain, "example.test")

    def test_non_http_or_credential_urls_are_rejected(self) -> None:
        for url in ("ftp://example.test/a", "https://name:secret@example.test/a", "example.test/a"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    SearchResultItem(
                        "r1", "Title", url, "snippet", "example.test", None,
                        datetime.now(timezone.utc), 1, "official", "fake_search",
                    )

    def test_query_is_bounded_and_source_is_allowlisted(self) -> None:
        with self.assertRaises(ValueError):
            SearchQuery("q1", "x" * 501, "user_explicit", 1)
        with self.assertRaises(ValueError):
            SearchQuery("q1", "safe", "unknown", 1)


if __name__ == "__main__":
    unittest.main()
