# AMaS Admin Commands

This reference is generated from the command metadata registry and lists only supported admin commands.
It is documentation data and does not alter Discord registration, authorization, execution, or feature gates.

## Access legend

- Owner in admin channel: configured owner in a configured admin channel.
- Creator in admin channel: configured Creator in a configured admin channel.
- Owner + Creator in admin channel: both access conditions are required.

## Warning legend

- None: read-only or no extra operational warning.
- Caution: confirm the output scope and feature condition first.
- Strong warning: may change state or expose sensitive administrative data; confirm the impact first.

## Persona / Character

### `/ami-debug chat-mode-assistant`

Select the Assistant fallback chat mode.

- Access: Owner + Creator in admin channel
- Warning: Caution
- Operation: Mutating
- Persistence: The global requested chat mode is retained across restarts.
- Reversal: Use /ami-debug chat-mode-character when the Character mode is available.
- Confirmation: Not required.
- Feature dependency: Chat runtime mode service must be available.

### `/ami-debug chat-mode-character`

Select the Character chat mode.

- Access: Owner + Creator in admin channel
- Warning: Caution
- Operation: Mutating
- Persistence: The global requested chat mode is retained across restarts.
- Reversal: Use /ami-debug chat-mode-assistant to select the fallback mode.
- Confirmation: Not required.
- Feature dependency: Character chat mode must be available.

### `/ami-debug chat-mode-status`

Show the requested and effective chat mode.

- Access: Owner + Creator in admin channel
- Warning: None
- Operation: Read-only
- Persistence: Reads the retained global chat-mode preference.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Chat runtime mode service must be available.

### `/ask message:<text>`

Send a routed chat request to AMaS from the admin channel.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Mutating
- Persistence: A successful request can retain conversation and usage records.
- Reversal: Context can be managed by the existing context administration commands.
- Confirmation: Not required.
- Feature dependency: Admin slash chat must be enabled

## Resonance

### `/ami-debug resonance-freeze-off`

Resume automatic resonance mutations.

- Access: Owner + Creator in admin channel
- Warning: Caution
- Operation: Mutating
- Persistence: The global freeze setting is retained across restarts.
- Reversal: Use /ami-debug resonance-freeze-on to pause automatic mutations.
- Confirmation: Not required.
- Feature dependency: Resonance administration must be available.

### `/ami-debug resonance-freeze-on`

Pause automatic resonance mutations.

- Access: Owner + Creator in admin channel
- Warning: Caution
- Operation: Mutating
- Persistence: The global freeze setting is retained across restarts.
- Reversal: Use /ami-debug resonance-freeze-off to resume automatic mutations.
- Confirmation: Not required.
- Feature dependency: Resonance administration must be available.

### `/ami-debug resonance-freeze-status`

Show whether automatic resonance mutations are paused.

- Access: Owner + Creator in admin channel
- Warning: None
- Operation: Read-only
- Persistence: Reads the retained global freeze setting.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Resonance administration must be available.

### `/ami-debug resonance-history target:<member> [limit:1..20]`

Show bounded resonance audit history for one member.

- Access: Owner + Creator in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads retained guild-scoped persona history.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Resonance administration must be available.

### `/ami-debug resonance-history-id user_id:<decimal-id> [limit:1..20]`

Show bounded resonance audit history for one current member.

- Access: Owner + Creator in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads retained guild-scoped persona history.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Resonance administration must be available.

### `/ami-debug resonance-set target:<member> value:<15..80> expected_revision:<number> reason:<choice>`

Set one guild member's resonance revision.

- Access: Owner + Creator in admin channel
- Warning: Strong warning
- Operation: Mutating
- Persistence: Appends a retained guild-scoped persona revision.
- Reversal: Apply a later valid revision; there is no generic undo.
- Confirmation: The current revision is required.
- Feature dependency: Resonance administration must be available.

### `/ami-debug resonance-set-id user_id:<decimal-id> value:<15..80> expected_revision:<number> reason:<choice>`

Set one current guild member's resonance revision.

- Access: Owner + Creator in admin channel
- Warning: Strong warning
- Operation: Mutating
- Persistence: Appends a retained guild-scoped persona revision.
- Reversal: Apply a later valid revision; there is no generic undo.
- Confirmation: The current revision is required.
- Feature dependency: Resonance administration must be available.

### `/ami-debug resonance-show target:<member>`

Inspect one guild member's resonance profile.

- Access: Owner + Creator in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads the existing guild-scoped persona record.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Resonance administration must be available.

### `/ami-debug resonance-show-id user_id:<decimal-id>`

Inspect one current guild member's resonance profile.

- Access: Owner + Creator in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads the existing guild-scoped persona record.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Resonance administration must be available.

## Search

### `/search_status`

Show the guarded Search subsystem status.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads current search status metadata.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Search subsystem must be initialized.

## Memory / Context

### `/admin_clear channel:<text-channel>`

Clear retained conversation context for a selected channel.

- Access: Owner in admin channel
- Warning: Strong warning
- Operation: Mutating
- Persistence: Deletes the selected retained context when persistence is enabled.
- Reversal: Cannot be undone.
- Confirmation: Not required.
- Feature dependency: Context administration must be available.

### `/context_export channel:<text-channel>`

Export retained conversation context as an ephemeral attachment.

- Access: Owner in admin channel
- Warning: Strong warning
- Operation: Read-only
- Persistence: Reads retained conversation context; the export is not durably stored.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Context administration must be available.

### `/context_inspect channel:<text-channel> [limit:1..20]`

Inspect bounded context metadata for a selected channel.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads existing context metadata.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Context administration must be available.

### `/context_preview channel:<text-channel> [limit:1..5]`

Preview bounded retained conversation text.

- Access: Owner in admin channel
- Warning: Strong warning
- Operation: Read-only
- Persistence: Reads retained conversation context.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Context administration must be available.

### `/context_remove_last channel:<text-channel> [confirmation_code:<text>] [confirm:<true|false>]`

Prepare or remove the last retained formal exchange.

- Access: Owner in admin channel
- Warning: Strong warning
- Operation: Mutating
- Persistence: A confirmed operation removes the last retained exchange.
- Reversal: Cannot be undone.
- Confirmation: A matching short-lived confirmation code and confirm=true are required to apply.
- Feature dependency: Context administration must be available.

### `/context_status channel:<text-channel>`

Show safe context statistics for a selected channel.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads existing context metadata.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Context administration must be available.

### `/memory_status`

Show aggregate durable-memory status.

- Access: Owner in admin channel
- Warning: None
- Operation: Read-only
- Persistence: Reads existing durable-memory metadata.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Durable memory must be available.

## Maintenance

### `/ami-debug maintenance-off`

Disable normal maintenance mode.

- Access: Creator in admin channel
- Warning: Strong warning
- Operation: Mutating
- Persistence: The global maintenance state is retained across restarts.
- Reversal: Use /ami-debug maintenance-on.
- Confirmation: Not required.
- Feature dependency: Maintenance service must be available.

### `/ami-debug maintenance-on`

Enable maintenance mode for eligible chat and search requests.

- Access: Creator in admin channel
- Warning: Strong warning
- Operation: Mutating
- Persistence: The global maintenance state is retained across restarts.
- Reversal: Use /ami-debug maintenance-off.
- Confirmation: Not required.
- Feature dependency: Maintenance service must be available.

### `/ami-debug maintenance-status`

Show the current maintenance mode state.

- Access: Creator in admin channel
- Warning: None
- Operation: Read-only
- Persistence: Reads the retained global maintenance state.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Maintenance service must be available.

## Diagnostics / Observability

### `/health`

Show guarded application health metadata.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads current runtime health metadata.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Observability must be initialized.

### `/recent_errors [hours:1..24]`

Show bounded aggregate recent error categories.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads bounded observability records.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Observability must be initialized.

### `/version`

Show guarded runtime version metadata.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads current runtime version metadata.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Observability must be initialized.

## Runtime / Status

### `/ami-debug status admin`

Show a compact admin-safe runtime status summary.

- Access: Owner in admin channel
- Warning: None
- Operation: Read-only
- Persistence: No persistent state is changed.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Admin status service must be available.

### `/ami-debug status preview`

Preview the safe public status message without publishing it.

- Access: Owner in admin channel
- Warning: None
- Operation: Read-only
- Persistence: No persistent state is changed.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Public status service must be available.

### `/ami-debug status publish`

Create or update the safe public status message.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Mutating
- Persistence: Retains the approved announcement reference for later updates.
- Reversal: A later publish replaces the current announcement.
- Confirmation: Not required.
- Feature dependency: Public status service must be available.

## Usage / Quota

### `/quota_status`

Show guarded quota and concurrency settings.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads existing usage configuration metadata.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Usage reporting must be available.

### `/usage failures`

Show aggregate usage failure categories.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads existing usage accounting data.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Usage reporting must be available.

### `/usage guild`

Show this server's aggregate usage totals.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads existing usage accounting data.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Usage reporting must be available.

### `/usage limits`

Show configured quota limits.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads existing usage configuration metadata.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Usage reporting must be available.

### `/usage providers`

Show aggregate usage totals by configured route.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads existing usage accounting data.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Usage reporting must be available.

### `/usage today`

Show today's aggregate usage totals.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads existing usage accounting data.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Usage reporting must be available.

### `/usage user user:<user> [days:1..30]`

Show one user's bounded usage totals.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads existing usage accounting data.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Usage reporting must be available.

### `/usage_cleanup [confirm:<true|false>]`

Preview or remove expired usage records according to configured retention.

- Access: Owner in admin channel
- Warning: Strong warning
- Operation: Read with bounded cleanup
- Persistence: A confirmed operation removes expired retained usage records.
- Reversal: Cannot be undone.
- Confirmation: confirm=true is required to remove records.
- Feature dependency: Usage reporting must be available.

### `/usage_today [provider:<choice>] [guild:<true|false>]`

Show a richer daily usage report.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads existing usage accounting data.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Usage reporting must be available.

### `/usage_user user:<user> [days:1..30]`

Show one user's recent usage report.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Read-only
- Persistence: Reads existing usage accounting data.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: Usage reporting must be available.

## GPT / Provider

### `/gpt prompt:<text> [image:<attachment>] [image2:<attachment>] [image3:<attachment>] [image4:<attachment>] [target_message_id:<integer>]`

Use the optional premium chat route.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Mutating
- Persistence: A successful request can retain conversation and usage records.
- Reversal: Context can be managed by the existing context administration commands.
- Confirmation: Not required.
- Feature dependency: GPT Premium must be enabled

### `/gpt_status`

Show guarded optional premium-route status.

- Access: Owner in admin channel
- Warning: None
- Operation: Read-only
- Persistence: Reads current optional-route status metadata.
- Reversal: Not applicable.
- Confirmation: Not required.
- Feature dependency: GPT Premium status must be initialized.

## Other

### `/admin help [category:<choice>] [command:<text>]`

Show the deterministic administrative command index or one command's help.

- Access: Owner in admin channel
- Warning: None
- Operation: Read-only
- Persistence: No persistent state is changed.
- Reversal: Not applicable.
- Confirmation: Not required.

### `/admin user-help preview`

Preview the public User Features & Commands announcement.

- Access: Owner in admin channel
- Warning: None
- Operation: Read-only
- Persistence: No persistent state is changed.
- Reversal: Not applicable.
- Confirmation: Not required.

### `/admin user-help publish`

Create or update the public User Features & Commands announcement.

- Access: Owner in admin channel
- Warning: Caution
- Operation: Mutating
- Persistence: Retains the approved announcement reference for later updates.
- Reversal: A later publish replaces the current announcement.
- Confirmation: Not required.
