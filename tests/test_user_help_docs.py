"""B3 user guide must remain generated from the public-safe metadata layers."""

from __future__ import annotations

from pathlib import Path
import unittest

from services.user_help.metadata import USER_FEATURE_METADATA
from services.user_help.renderer import (
    render_user_guide_markdown,
    user_help_command_records,
)


class UserHelpDocsTests(unittest.TestCase):
    def test_checked_in_user_guide_equals_shared_renderer(self) -> None:
        documentation = Path("docs/USER_GUIDE.md").read_text(encoding="utf-8")

        self.assertEqual(documentation, render_user_guide_markdown())

    def test_user_guide_covers_features_commands_and_privacy_boundaries(self) -> None:
        documentation = Path("docs/USER_GUIDE.md").read_text(encoding="utf-8")

        self.assertEqual(len(USER_FEATURE_METADATA), 15)
        for feature in USER_FEATURE_METADATA:
            self.assertIn(feature.title, documentation)
        for record in user_help_command_records():
            self.assertIn(f"`{record.path}`", documentation)
        for heading in (
            "## Getting Started",
            "## Public Commands",
            "## Chat",
            "## Images",
            "## Search & Sources",
            "## Memory",
            "## Resonance",
            "## Limits & Privacy",
            "## Availability and uncertainty",
        ):
            self.assertIn(heading, documentation)

    def test_user_guide_excludes_admin_and_private_source_details(self) -> None:
        documentation = Path("docs/USER_GUIDE.md").read_text(encoding="utf-8").lower()

        for forbidden in (
            "/admin",
            "/ami-debug",
            "provider",
            "openai",
            "deepseek",
            "handlers/",
            "services/",
            "data/",
            "api key",
        ):
            self.assertNotIn(forbidden, documentation)


if __name__ == "__main__":
    unittest.main()
