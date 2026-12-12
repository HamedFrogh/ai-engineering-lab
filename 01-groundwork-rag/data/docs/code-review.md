# Code Review Guidelines

## Pull request size

Keep pull requests under 400 changed lines where possible. Larger changes should be split into a stack of smaller pull requests that can be reviewed one at a time.

## Approvals

Every pull request needs one approving review before it is merged. Changes to infrastructure, authentication or billing code need two approvals, and one of them must come from the owning team listed in the CODEOWNERS file.

All required CI checks must pass before merging. Pull requests are merged with squash merge so that main keeps a clean, linear history.

## Review turnaround

Reviewers aim to give a first response within one business day. If a pull request blocks an incident fix, ask for a review in the #incidents channel and expect a response within one hour.

## What reviewers look for

Reviewers check correctness first, then tests, security, readability and naming. Comments that are suggestions rather than requirements are prefixed with "nit:". The author resolves each comment or explains why they disagree.
