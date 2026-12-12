# On-call Runbook

## Rotation

Each product team runs a weekly on-call rotation that starts every Monday at 10:00 local time. One engineer is primary and one is secondary. Shifts are scheduled in PagerDuty at least four weeks ahead, and swaps must be recorded in PagerDuty, not only agreed in chat.

New engineers shadow two full rotations as secondary before they take a primary shift.

## Response times

The primary must acknowledge a page within 5 minutes during the shift. If the primary does not acknowledge, the page escalates to the secondary after 10 minutes and to the engineering manager after 20 minutes.

For SEV1 and SEV2 incidents the responder joins the incident bridge within 15 minutes of acknowledging. See the incident severity guide for how severities are defined.

## Handoff

At the end of a shift, the outgoing primary writes a handoff note in the #oncall-handoff channel. The note lists open incidents, alerts that fired more than three times, and any work that was paused. The incoming primary confirms they have read it before the outgoing primary goes off call.

## Compensation and rest

Engineers receive one day of time off in lieu for every weekend day they are on call. If a night page keeps you up for more than an hour, you can start the next workday up to four hours late without asking.

## Noisy alerts

Any alert that pages three or more times in one week without needing action is labelled noisy. The on-call engineer opens a ticket to tune or delete it before the end of their shift.
