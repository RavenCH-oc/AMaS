"""B2 docs must remain byte-for-byte derived from the metadata registry."""

from __future__ import annotations

from pathlib import Path
import unittest

from services.admin_help import admin_help_records, render_admin_commands_markdown
from services.command_metadata import HelpVisibility, records_with_visibility


class AdminCommandsDocsTests(unittest.TestCase):
    def test_checked_in_docs_equal_registry_renderer(self) -> None:
        documentation = Path("docs/ADMIN_COMMANDS.md").read_text(encoding="utf-8")

        self.assertEqual(documentation, render_admin_commands_markdown())

    def test_docs_include_exactly_the_admin_help_visible_records(self) -> None:
        documentation = Path("docs/ADMIN_COMMANDS.md").read_text(encoding="utf-8")
        visible = admin_help_records()

        self.assertEqual(len(visible), 45)
        for record in visible:
            self.assertIn(f"`{record.syntax}`", documentation)
        for visibility in (HelpVisibility.INTERNAL_ONLY, HelpVisibility.LEGACY_RETIRED):
            for record in records_with_visibility(visibility):
                self.assertNotIn(record.path, documentation)

    def test_docs_exclude_known_private_or_retired_wording(self) -> None:
        documentation = Path("docs/ADMIN_COMMANDS.md").read_text(encoding="utf-8")

        for forbidden in (
            "Ask DeepSeek",
            "/ami-debug update-status",
            "/ami-debug image-trace recent",
            "handlers/",
            "services/",
            "data/",
            "123456789",
        ):
            self.assertNotIn(forbidden, documentation)


if __name__ == "__main__":
    unittest.main()
