# Incident Severity Guide

## Severity levels

- SEV1: the product is down or customer data is at risk for many customers. Examples: login fails for everyone, a data breach is suspected, or payments fail across regions.
- SEV2: a major feature is broken or badly degraded for many customers, and there is no workaround.
- SEV3: a feature is degraded for some customers, or there is a workaround.
- SEV4: a minor issue with little customer impact, such as a cosmetic bug or a slow internal report.

When in doubt, choose the higher severity. It is cheaper to downgrade an incident than to escalate one late.

## Roles

Every SEV1 and SEV2 incident has an incident commander and a communications lead. The incident commander coordinates the response and makes decisions; they do not debug. The communications lead posts updates.

## Communication

For SEV1 incidents, the communications lead posts a status page update within 30 minutes of the incident starting and then at least every 60 minutes until it is resolved. For SEV2 incidents, internal updates go to the #incidents channel every 2 hours.

Customer support must be told about every SEV1 and SEV2 incident before the first status page update goes out.

## Postmortems

A blameless postmortem is required for every SEV1 and SEV2 incident. The draft is due within 5 business days of resolution and is reviewed at the weekly reliability meeting. Each postmortem lists action items with an owner and a due date. SEV3 incidents need a postmortem only if they happen more than twice in a month.
