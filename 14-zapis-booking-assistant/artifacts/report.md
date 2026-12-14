# Zapis benchmark

Sample business: Aru Beauty Studio (3 staff, 6 services, Asia/Almaty). Clock fixed at 2026-12-14T09:00. Rule-based reading only (no AI), so every number below is reproducible offline.

## Conversations

600 simulated customers write in Russian, Kazakh or English, asking for a service, a day and sometimes a time or part of the day, then answer the assistant's questions. Every 20 customers get a fresh calendar that is already about 30% booked (2,891 walk-in bookings in total), so many asked-for times are taken and the assistant has to offer others.

| Language | Customers | Right booking |
|---|---|---|
| Russian | 186 | 100.0% |
| Kazakh | 206 | 100.0% |
| English | 208 | 100.0% |
| **All** | 600 | **100.0%** |

- Mean turns to a confirmed booking: 3.9 (opening message, pick, name and phone, yes).
- Asked for an exact time that was free: 70, and got exactly it: 70. Asked for a taken time: 290, offered the nearest free times instead.
- Cancel by chat: 100/100. Reschedule by chat to the next day: 98/100 (the rest land on a later day when the next day is full).
- Reply time: p50 0.8 ms, p99 5.05 ms.

The simulated phrasings and the parser were written by the same person, so 100% here means the common phrasings are covered, not that every real customer will be understood. The messy set below is the harder test.

## Messy, hand-written messages

Typos, slang, transliteration ("manikyur zavtra v 5"), voice-to-text and mixed Russian and Kazakh. Scored on whether service, day and time are all read exactly right.

| Set | Messages | Exactly right |
|---|---|---|
| Dev (used to improve the parser) | 40 | 98% |
| Held out (never used for tuning) | 25 | **92%** |

Held-out misses (the assistant then asks a follow-up question instead of guessing):

- "шаш қидыру керек сәрсенбі сағат 15:00": expected ['haircut', '2026-12-16', '15:00'], read [None, '2026-12-16', '15:00']
- "any time for colouring next tuesday?": expected ['coloring', '2026-12-22', None], read ['coloring', '2026-12-15', None]

## Double booking

64 threads, each with its own SQLite connection, try to book the same slot at the same moment: **1 wins**, the rest get `taken`. Then 16 threads book at random for a month (242 bookings made): **0 overlaps** for any staff member.

## Availability

On 40 random calendars, every 15-minute start for every service and staff member was checked against a slow checker written straight from the rules (hours, breaks, 10-minute buffer, lead time, closed days): 69,120 slots, **0 mismatches**.

## Reminders

172 bookings made at random moments over three weeks, the timer ticking every 5 minutes. Reminders 24 h and 2 h before; a reminder whose moment passed before the booking was made is skipped. Sent 273: late 0, missing 0, doubled 0, unwanted 0, after the start 0.

## Gates

- [x] simulated customers: >= 95% end with the right booking
- [x] every language >= 90%
- [x] a free time the customer asked for is always the one booked
- [x] every cancel by chat goes through
- [x] >= 90% of reschedules by chat go through
- [x] 64 parallel bookings of one slot: exactly 1 wins
- [x] no overlapping bookings after a month of parallel booking
- [x] availability matches a brute-force checker on every slot
- [x] reminders: none late, missing, doubled, unwanted or after the start
- [x] hand-written messy messages (held out): >= 80% read exactly right
- [x] p99 reply time under 50 ms (no AI)

Run time: 12.2 s.
