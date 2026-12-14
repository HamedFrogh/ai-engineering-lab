## Load test (sqlite, 3 workers)

24 people at once made 48 notes (24 recorded live in pieces, 24 uploaded), 62.2 minutes of real audio files made with ffmpeg, cut into 1-minute parts. The speech model is a stand-in that reads a tag hidden in each file.

| Check | Result |
|---|---|
| Notes finished | 48 / 48 |
| Transcripts containing someone else's audio | 0 |
| Transcripts with missing or extra parts | 0 |
| Duplicate segments | 0 |
| Summaries missing the spoken action item | 0 |
| People charged the wrong minutes | 0 |
| Audio kept or deleted against the person's choice | 0 |
| Audio parts transcribed twice | 0 of 93 |
| Wait from upload to finished note, p50 / p95 | 8.39 s / 14.96 s (gate 60 s) |

Things that must be refused or handled:

- ✅ a piece sent twice is ignored (207 times)
- ✅ chunk sent out of order is refused with the expected number (8 times)
- ✅ pressing Stop twice is harmless (6 times)
- ✅ someone else's note
- ✅ someone else's export
- ✅ someone else's audio
- ✅ adding audio to someone else's note
- ✅ renaming someone else's note
- ✅ deleting someone else's note
- ✅ retrying someone else's note
- ✅ note id with a path in it
- ✅ not signed in
- ✅ no CSRF header
- ✅ recording without confirming consent
- ✅ recording with consent as a string
- ✅ upload without confirming consent
- ✅ upload that isn't audio
- ✅ unknown export format
- ✅ note still there after the attempts above
- ✅ a piece bigger than the limit
- ✅ export before the note is done
- ✅ daily note limit
- ✅ export md
- ✅ export txt
- ✅ export srt
- ✅ export vtt
- ✅ export pdf

- ✅ A worker stopped dead while transcribing part 2 of 3; nobody touched the note until its lease ran out, then another worker finished it: 15/15 segments, 0 duplicates, 3 minutes charged (should be 3).
- ✅ Two workers on one queue of 16 notes: 32 parts transcribed (expected 32), 0 twice.
- ✅ A recording whose browser vanished was finished and transcribed after 20 quiet minutes, and not before.

All gates pass.
