# Agora load test

40 simulated people on sqlite, against fake Gemini, OpenRouter and Ollama servers that speak the real wire formats and fail on purpose (429s, 5xx, hangs, answers that break off). Took 19.2 s.

| Check | Result |
|---|---|
| Questions sent at once | 240 from 40 people, 39 with an image |
| Questions with an image answered by a model that can see | 36 of 39 |
| Answered | 233 (205 only because fallback moved to another model) |
| Cut off mid-answer (kept, marked) | 4 |
| No model could answer, clear message shown | 3 |
| Server errors / answers that never ended | 0 / 0 |
| Time to first word | p50 621.3 ms, p95 1028.5 ms |
| Stored answer equals streamed answer | 240 of 240 |
| Answer was for the person who asked | 233 of 233 |
| Free-quota caps exceeded (upstream's own log) | **0**. gemini: 25 sent (cap 60), busiest minute 25 (cap 25); openrouter: 20 sent (cap 50), busiest minute 20 (cap 20); ollama: 239 sent (cap 100000), busiest minute 239 (cap 600) |
| Images sent to a model that can't see | **0** |
| Requests mixing two people's chats | **0** |
| Very long chat (6 x 27k characters) sent past the budget | **0** times |
| Stop pressed mid-answer, partial answer saved | 8 of 8 |
| Burst of 12 messages, limit 6 a minute | 6 accepted, 6 refused |
| Attempts to read, rename, delete or reuse someone else's chats and files | 144 tried, **0** worked |
| Every model out (quota used, local model down) | 5 of 5 got a clear 'busy' message |

Answers by model: gemini:gemini-3.8-flash 20, ollama:llama3.2:3b 158, ollama:llava:7b 41, openrouter:deepseek/deepseek-chat:free 14, openrouter:meta-llama/llama-4-scout:free 4.

Upstream outcomes: broke 4, down 10, failed_429 3, failed_500 10, failed_503 2, hung 2, ok 253.

## Gates

All gates pass.
