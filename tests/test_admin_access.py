"""Unit tests for pure owner-plus-admin-channel authorization."""

import unittest

from services.admin_access import (
    AdminAccessControl,
    InvalidAdminChannelError,
    NotOwnerError,
)
from services.config_loader import AdminSettings


class AdminAccessControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.access = AdminAccessControl(
            AdminSettings(
                owner_user_ids=frozenset({100}),
                admin_channel_ids=frozenset({999}),
            )
        )

    def test_owner_in_admin_channel_is_authorized(self) -> None:
        self.assertTrue(self.access.is_owner(100))
        self.assertTrue(self.access.is_admin_channel(999))
        self.assertTrue(self.access.is_authorized(100, 999))
        self.access.require_authorized(100, 999)

    def test_owner_in_wrong_channel_is_denied(self) -> None:
        self.assertFalse(self.access.is_authorized(100, 888))
        with self.assertRaises(InvalidAdminChannelError):
            self.access.require_authorized(100, 888)

    def test_non_owner_in_admin_channel_is_denied(self) -> None:
        self.assertFalse(self.access.is_authorized(200, 999))
        with self.assertRaises(NotOwnerError):
            self.access.require_authorized(200, 999)

    def test_non_owner_in_wrong_channel_and_unlisted_dm_are_denied(self) -> None:
        self.assertFalse(self.access.is_authorized(200, 888))
        self.assertFalse(self.access.is_authorized(100, None))

    def test_display_name_is_not_an_authorization_input(self) -> None:
        self.assertFalse(self.access.is_owner(101))
        self.assertTrue(self.access.is_owner(100))


if __name__ == "__main__":
    unittest.main()
