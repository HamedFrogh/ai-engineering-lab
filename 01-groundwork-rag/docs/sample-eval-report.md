# Groundwork evaluation report

- **Result:** PASSED
- **Run at:** 2026-12-12T10:54:25+00:00
- **Answer model:** extractive-offline
- **Faithfulness judge:** lexical
- **Cases:** 28 (0 errors)

## Metrics

| Metric | Value | Threshold |
|---|---|---|
| hit_rate | 1.00 | 0.85 |
| mrr | 1.00 | 0.70 |
| refusal_accuracy | 1.00 | 0.85 |
| fact_recall | 0.89 | 0.60 |
| citation_validity | 1.00 | 0.95 |
| citation_precision | 0.97 | – |
| faithfulness | 1.00 | 0.80 |
| latency_p50_ms | 0.50 | – |
| latency_p95_ms | 0.80 | – |

## Cases

| Case | Answerable | Refused | Hit | Facts | Cited ok | Faithful | ms |
|---|---|---|---|---|---|---|---|
| oncall-ack | yes | no | yes | 1.00 | yes | 1.00 | 1 |
| oncall-escalation | yes | no | yes | 1.00 | yes | 1.00 | 1 |
| oncall-weekend | yes | no | yes | 1.00 | yes | 1.00 | 0 |
| oncall-noisy | yes | no | yes | 0.50 | yes | 1.00 | 0 |
| oncall-handoff | yes | no | yes | 1.00 | yes | 1.00 | 1 |
| sev1-definition | yes | no | yes | 0.00 | yes | 1.00 | 1 |
| sev1-status-page | yes | no | yes | 1.00 | yes | 1.00 | 1 |
| postmortem-due | yes | no | yes | 1.00 | yes | 1.00 | 1 |
| ic-role | yes | no | yes | 1.00 | yes | 1.00 | 1 |
| deploy-window | yes | no | yes | 1.00 | yes | 1.00 | 1 |
| deploy-rollback | yes | no | yes | 1.00 | yes | 1.00 | 1 |
| deploy-canary | yes | no | yes | 1.00 | yes | 1.00 | 0 |
| deploy-freeze | yes | no | yes | 1.00 | yes | 1.00 | 1 |
| deploy-migrations | yes | no | yes | 0.00 | yes | 1.00 | 0 |
| prod-access-expiry | yes | no | yes | 1.00 | yes | 1.00 | 0 |
| secret-rotation | yes | no | yes | 1.00 | yes | 1.00 | 0 |
| lost-laptop | yes | no | yes | 1.00 | yes | 1.00 | 0 |
| pr-approvals-infra | yes | no | yes | 1.00 | yes | 1.00 | 1 |
| pr-size | yes | no | yes | 1.00 | yes | 1.00 | 0 |
| learning-budget | yes | no | yes | 1.00 | yes | 1.00 | 0 |
| dev-setup | yes | no | yes | 1.00 | yes | 1.00 | 0 |
| api-free-limit | yes | no | yes | 1.00 | yes | 1.00 | 0 |
| api-429 | yes | no | yes | 1.00 | yes | 1.00 | 0 |
| unanswerable-parental-leave | no | yes | – | – | – | – | 0 |
| unanswerable-salary | no | yes | – | – | – | – | 0 |
| unanswerable-ceo | no | yes | – | – | – | – | 0 |
| unanswerable-kubernetes | no | yes | – | – | – | – | 0 |
| unanswerable-offtopic | no | yes | – | – | – | – | 0 |

## Cases to look at

### oncall-noisy: When is an alert considered noisy and what should I do about it?
- Retrieved: on-call-runbook.md
- Answer: Any alert that pages three or more times in one week without needing action is labelled noisy. [1]

### sev1-definition: What counts as a SEV1 incident?
- Retrieved: incident-severity.md, on-call-runbook.md
- Answer: For SEV1 incidents, the communications lead posts a status page update within 30 minutes of the incident starting and then at least every 60 minutes until it is resolved. [1] Customer support must be told about every SEV1 and SEV2 incident before the first status page update goes out. [1] Every SEV1 and SEV2 incident has an incident commander and a communications lead. [2]

### deploy-migrations: How should database schema migrations be shipped?
- Retrieved: deployment-guide.md, api-rate-limits.html
- Answer: Schema migrations ship in a separate release before the code that needs them. [1]
