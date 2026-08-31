"""Single, explicit policy for owner-only *user scope* usage exemptions."""

from dataclasses import dataclass

from services.config_loader import OwnerBypassSettings


@dataclass(frozen=True, slots=True)
class UsageAdmissionContext:
    """Content-free identity and bypass decisions for one request."""

    is_owner: bool
    bypass_user_rate_limits: bool
    bypass_user_daily_limits: bool
    bypass_user_token_limits: bool
    bypass_user_cost_limits: bool
    bypass_gpt_cooldown: bool

    @property
    def limit_bypassed(self) -> bool:
        return any((
            self.bypass_user_rate_limits,
            self.bypass_user_daily_limits,
            self.bypass_user_token_limits,
            self.bypass_user_cost_limits,
            self.bypass_gpt_cooldown,
        ))

    @property
    def bypass_reason(self) -> str | None:
        return "owner_user_scope" if self.limit_bypassed else None


class OwnerBypassPolicy:
    """Resolve all owner exemptions in one place; never exempts global/provider limits."""

    def __init__(self, owner_user_ids: tuple[int, ...], settings: OwnerBypassSettings) -> None:
        self._owner_user_ids = frozenset(owner_user_ids)
        self._settings = settings

    def is_owner(self, user_id: int) -> bool:
        return type(user_id) is int and user_id in self._owner_user_ids

    def for_user(self, user_id: int) -> UsageAdmissionContext:
        is_owner = self.is_owner(user_id)
        enabled = is_owner and self._settings.enabled
        return UsageAdmissionContext(
            is_owner=is_owner,
            bypass_user_rate_limits=enabled and self._settings.bypass_user_rate_limits,
            bypass_user_daily_limits=enabled and self._settings.bypass_user_daily_limits,
            bypass_user_token_limits=enabled and self._settings.bypass_user_token_limits,
            bypass_user_cost_limits=enabled and self._settings.bypass_user_cost_limits,
            bypass_gpt_cooldown=enabled and self._settings.bypass_gpt_cooldown,
        )
