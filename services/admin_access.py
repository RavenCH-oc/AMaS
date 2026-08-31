"""Pure, reusable authorization checks for privileged bot operations."""

from services.config_loader import AdminSettings


class AdminAccessDeniedError(PermissionError):
    """Base error raised when an administrative operation is not authorized."""


class NotOwnerError(AdminAccessDeniedError):
    """Raised when the requester is not a configured bot owner."""


class InvalidAdminChannelError(AdminAccessDeniedError):
    """Raised when an operation is attempted outside a configured admin channel."""


class AdminAccessControl:
    """Require both configured owner identity and admin-channel membership."""

    def __init__(self, settings: AdminSettings) -> None:
        self._settings = settings

    def is_owner(self, user_id: int) -> bool:
        """Return whether a stable Discord user ID is a configured owner."""
        return user_id in self._settings.owner_user_ids

    def is_admin_channel(self, channel_id: int | None) -> bool:
        """Return whether the operation channel is an approved admin channel."""
        return channel_id is not None and channel_id in self._settings.admin_channel_ids

    def is_authorized(self, user_id: int, channel_id: int | None) -> bool:
        """Return whether both authorization conditions are satisfied."""
        return self.is_owner(user_id) and self.is_admin_channel(channel_id)

    def require_authorized(self, user_id: int, channel_id: int | None) -> None:
        """Raise a reason-specific error unless the requester is fully authorized."""
        if not self.is_owner(user_id):
            raise NotOwnerError("Requester is not a configured bot owner.")
        if not self.is_admin_channel(channel_id):
            raise InvalidAdminChannelError(
                "Administrative commands require a configured admin channel."
            )
