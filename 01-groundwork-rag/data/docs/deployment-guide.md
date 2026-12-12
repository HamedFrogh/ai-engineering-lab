# Deployment Guide

## Deploy windows

Production deploys run Monday to Thursday between 09:00 and 16:00 UTC. Friday deploys need approval from the engineering manager on call. Hotfixes for SEV1 or SEV2 incidents can be deployed at any time.

During the year-end code freeze, from December 20 to January 3, only hotfixes and security patches are deployed.

## How a release goes out

1. Merge to main. CI builds an image and tags the release with the commit SHA.
2. The release deploys to staging automatically and the smoke test suite runs.
3. Start the production rollout with `nw deploy start <release>`.
4. The canary stage sends 5% of traffic to the new release for 30 minutes.
5. If the error rate and p95 latency stay within 10% of the previous release, the rollout continues to 25%, 50% and 100%.

## Rollback

Roll back with `nw deploy rollback --to <release>`. A rollback skips the canary stage and completes in about 5 minutes. Roll back first and investigate later: if a deploy might be the cause of an incident, the on-call engineer rolls it back without waiting for approval.

## Database migrations

Schema migrations ship in a separate release before the code that needs them. Every migration must be backward compatible with the currently deployed code, and destructive changes such as dropping a column wait at least one full release cycle.

## Feature flags

Risky changes ship behind a feature flag in LaunchDarkly. Flags older than 90 days are reviewed every month and removed when they are fully rolled out.
