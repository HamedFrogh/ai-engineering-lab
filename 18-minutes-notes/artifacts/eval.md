## Summary quality (local summariser, no AI)

| Test set | Meetings | Action items | Found (recall) | Correct (precision) | Owner right | Due date right | Decisions found | Points at the right moment |
|---|---|---|---|---|---|---|---|---|
| Synthetic English, speech-to-text noise | 400 | 1197 | 0.905 | 1.0 | 0.993 | 0.992 | 0.821 | 1.0 |
| Synthetic Russian, speech-to-text noise | 400 | 1189 | 0.891 | 0.977 | 1.0 | 0.851 | 0.804 | 1.0 |
| Synthetic English, clean text | 100 | 296 | 0.986 | 1.0 | 1.0 | 1.0 | 0.961 | 1.0 |
| Held-out, hand-written (en) | 4 | 12 | 0.5 | 0.667 | 1.0 | 0.833 | 0.333 | 1.0 |
| Held-out, hand-written (ru) | 2 | 4 | 0.75 | 0.75 | 1.0 | 0.667 | 0.5 | 1.0 |

Gates on the synthetic sets: action_recall ≥ 0.8, action_precision ≥ 0.8, owner_accuracy ≥ 0.85, due_accuracy ≥ 0.8, decision_recall ≥ 0.7, grounded ≥ 1.0.
The held-out transcripts were written after the rules were finished and were not used to tune them; they are small, so treat their numbers as rough.

Held-out en misses: lecture-en: email me your group names; sales-call-en: send me a short proposal I can show to my partner; standup-en: ping her today about the icons; study-group-en: Asel takes linear regression and Timur takes decision trees; study-group-en: do clustering; study-group-en: make a two-page summary of our topic

Held-out en extra items: sales-call-en: Check if we have an integration; standup-en: Write to them right after this; study-group-en: Book it

Held-out ru misses: lecture-ru: реализуйте обратное распространение для сети с одним скрытым слоем на numpy

Held-out ru extra items: planning-ru: Возьму на себя, обновлю

All gates pass.
