# drone-ops-assistant

A drone operations assistant that runs **entirely on my Mac Studio**. Ask it about FAA drone rules or
about my own drone projects and it answers in plain English with a citation for every claim, like
`[2] 14 CFR 107.29`. It also checks a planned flight against Part 107 and Remote ID and says
GO / NO-GO with the rule behind each problem.

No cloud API: a local LLM in [LM Studio](https://lmstudio.ai) writes the answers, a local embedding
model does the search, and nothing leaves the machine.

![demo](docs/demo.gif)

*Real answers streamed from Qwen3.8 27B (4-bit) on an M5 Max, not sped up. The last question has no answer
in the sources, so it refuses instead of guessing.*

## Results

On 65 held-out test questions, the same local model goes from **26% correct with no retrieval to 95%
correct with hybrid search**, and 93% are correct *and* cite the section that holds the answer (v2
settings below). With no retrieval it cites nothing and makes things up; with retrieval it refuses
every question its sources can't answer.

![results](results/chart.png)

### v2 (current): thinking off, 3,072-token budget

| Setup (Qwen3.8 27B 4-bit, k = 6) | Correct | Correct + cites the right rule | Refuses when it should | Wrongly refuses | Right rule retrieved | Median time |
|---|---|---|---|---|---|---|
| No retrieval (closed book) | 26.3% | 0.0% | 62.5% | 22.8% | – | 23.9 s |
| Keyword search (BM25) | 80.7% | 80.7% | 87.5% | 14.0% | 86.0% | 13.0 s |
| Embedding search | 96.5% | 94.7% | 100.0% | 3.5% | 96.5% | 13.4 s |
| **Hybrid (BM25 + embeddings)** | **94.7%** | **93.0%** | 100.0% | 5.3% | 93.0% | 13.4 s |

v1 lost two thirds of its misses to the 1,024-token budget: the model "thought" until it ran out and
never answered. For v2 I compared two fixes on the 17 dev questions only (hybrid, k = 6): thinking on
with a 3,072-token budget, and `--no-think` with the same budget. Both scored 93% grounded with no
blank answers; `--no-think` was faster (median 10.4 s vs 13.0 s), so it won the tie. (LM Studio's MLX
engine doesn't fully honour either "thinking off" switch on its own, so `--no-think` sends both
`/no_think` and `enable_thinking: false`; it shortens the reasoning rather than removing it.)

**Caveat:** v2 settings were chosen on dev only, but v1's test answers had been read before v2, so v2 is
not a fully blind result. v1 below is the blind one.

- 57 answerable + 8 unanswerable test questions. By topic (v2 hybrid): FAA rules 93%, my projects 100%.
- Embedding search alone edges out hybrid on this test set (94.7% vs 93.0% grounded, one question);
  hybrid stays the default because it was chosen on dev before the test runs.
- Speed on the M5 Max: first token in 1.5 s, 32 tokens/s, 13 s median for a full answer. Search
  itself takes milliseconds.

### v1: thinking on, 1,024-token budget (blind)

| Setup | Correct | Correct + cites the right rule | Refuses when it should | Wrongly refuses | Right rule retrieved | Median time |
|---|---|---|---|---|---|---|
| No retrieval (closed book) | 21.1% | 0.0% | 50.0% | 19.3% | – | 32.0 s |
| Keyword search (BM25) | 68.4% | 68.4% | 100.0% | 14.0% | 86.0% | 14.4 s |
| Embedding search | 73.7% | 71.9% | 100.0% | 1.8% | 96.5% | 15.2 s |
| **Hybrid (BM25 + embeddings)** | **77.2%** | **75.4%** | 87.5% | 3.5% | 93.0% | 15.4 s |

k (chunks per question) was picked on the dev questions before any test answer was read: k = 3 gave
73%, k = 6 and k = 10 both 80% grounded, so the smaller one won. Full tables, including the dev runs:
[results/SUMMARY.md](results/SUMMARY.md).

### Where it fails

v2 hybrid misses 4 of 65 test questions. All 4 are search misses (the right section wasn't in the top 6):

| Question | What happened |
|---|---|
| Which Part 107 rules can be waived? | § 107.205 not retrieved, so "Not in my sources" |
| Does Part 107 apply to recreational flyers under 44809? | § 107.1 not retrieved, so "Not in my sources" |
| Since when has Remote ID been required? | § 89.105 not retrieved, so "Not in my sources" |
| Remote ID broadcast module: can I fly beyond line of sight? | Correct "no", but it cited § 107.31 (also a valid rule) instead of the expected § 89.115 |

v1 hybrid missed 15: 10 ran out of the token budget (8 blank answers, 2 cut off), 4 were search misses,
and 1 was a correct refusal the grader didn't accept because it wasn't worded "Not in my sources."
The next gain is in search, not the model: these sections are found in the top 10 but not the top 6.

## What it knows

| Source | What it is | Size |
|---|---|---|
| 14 CFR Part 107 | Small drone rules: altitude, night, airspace, people, waivers, certificates | 60 sections |
| 14 CFR Part 89 | Remote ID | 35 sections |
| 49 U.S.C. 44809 | The law for recreational flyers (TRUST test, community-based organizations) | 9 subsections |
| My project READMEs | [drone-detector](https://github.com/ovbrav/drone-detector), [drone-synth](https://github.com/ovbrav/drone-synth), [drone-tracker](https://github.com/ovbrav/drone-tracker), [drone-audio](https://github.com/ovbrav/drone-audio) | 5 docs |

Regulation text comes from the official [eCFR API](https://www.ecfr.gov/developers/documentation/api/v1)
(as of 2026-12-09; refresh with `python scripts/fetch_sources.py`). Federal law and regulations are public domain.

## How it works

```
question ──► keyword search (BM25) ──┐
         └─► embedding search ───────┴─► merge (reciprocal rank fusion) ─► top 6 chunks
                                                                              │
          answer with [n] citations ◄── local LLM in LM Studio ◄── numbered sources + rules
```

1. **Chunking** (`droneops/corpus.py`). One chunk per regulation section (long ones split on paragraph
   boundaries, ~1,500 characters), one per README heading. Each chunk keeps a citation label.
2. **Search** (`droneops/search.py`). BM25 keyword search written in plain Python, plus cosine
   similarity on embeddings from LM Studio's `/v1/embeddings`. The two ranked lists are merged with
   reciprocal rank fusion. Keyword search catches exact terms like "anti-collision"; embeddings
   catch paraphrases like "how high can I go".
3. **Answering** (`droneops/answer.py`). The model gets numbered sources and strict rules: use only
   these sources, cite each claim, quote numbers exactly, and if the answer isn't there, say exactly
   "Not in my sources." Citations are parsed back out and shown with links.
4. **Preflight checker** (`droneops/preflight.py`). Plain if-statements, one per rule, so the GO/NO-GO
   never depends on the LLM. The LLM is only used (with `--brief`) to explain the findings.

## How it was measured

`eval/questions.jsonl` has 82 questions: 57 about the rules, 15 about my projects, and 10 that the
sources **can't** answer (e.g. "How much does it cost to register a drone?"), where the right reply is
to refuse. Each answerable question lists the section(s) that hold the answer and the facts a correct
answer must state (checked with regexes, so scoring is repeatable and needs no second LLM).

- **Correct**: every required fact is in the answer.
- **Grounded**: correct *and* it cites a section that actually contains the answer.
- **Abstains**: on the 10 unanswerable questions, says "Not in my sources." instead of guessing.

17 questions are a **dev** split used to choose settings; the other 65 are a **test** split that is
only scored, never used for tuning. The baseline is the same model with no retrieval ("closed book").

## Run it

Needs Python 3.11+, LM Studio with a chat model and an embedding model loaded, and its local server
started (Developer tab, or `lms server start`).

```bash
pip install -e .
droneops models                      # what LM Studio has loaded
droneops index                       # chunk + embed the sources (~10 s)
droneops ask "Can I fly at night under Part 107?"
droneops chat                        # interactive, keeps a little history
droneops preflight examples/night_event.toml --brief
droneops eval --split test           # score it
bash scripts/run_experiments.sh      # the full benchmark -> results/SUMMARY.md
```

No embedding model? `droneops index --no-embed` gives keyword search only.

## Preflight example

```
$ droneops preflight examples/night_event.toml
Preflight: Night festival over the crowd  ->  NO-GO

  [FAIL] 14 CFR 107.65       Last knowledge test or recurrent training was 31 calendar months ago; ...
  [FAIL] 14 CFR 107.51(b)    450 ft AGL is above the 400 ft limit ... (Waivable under 107.205.)
  [FAIL] 14 CFR 107.29       Night flight needs lighted anti-collision lighting visible for at least 3 statute miles.
  [FAIL] 14 CFR 107.41       Class D airspace needs prior ATC authorization (e.g. LAANC).
  [FAIL] 14 CFR 107.125(b)   Category 3 may not fly over open-air assemblies of people.
  [ok  ] 14 CFR 89.115(a)    Remote ID broadcast module: the pilot must keep the aircraft in sight the whole flight.
```

## Limits

- **Not legal advice.** It only knows the text it was given. It doesn't know about TFRs active today,
  local laws, LAANC grids, FAA advisory circulars, or Part 108 (BVLOS), which isn't final as of this data.
- Part 48 (registration) isn't in the sources yet, so registration questions get "Not in my sources."
- The preflight checker covers Part 107 flights only; recreational flights are flagged, not checked.
- The question set is small (82) and written by me, so differences of a few points are noise.
- Answers are graded with regexes, which can be too strict (one correct refusal was marked wrong) or
  too loose. I list every failure instead of hand-fixing the grader.
- Benchmarked on the 4-bit model: the 8-bit one didn't fit in memory next to another model server.

## Project layout

```
droneops/corpus.py     load + chunk the sources
droneops/search.py     BM25, embeddings, hybrid search (RRF), index save/load
droneops/llm.py        tiny OpenAI-compatible client for LM Studio (streaming, standard library only)
droneops/answer.py     prompt, citations, "Not in my sources." handling
droneops/preflight.py  rule-by-rule mission checker
droneops/evaluate.py   scoring
eval/                  the 82 questions and the script that writes them
scripts/               fetch sources, sync READMEs, run the benchmark, make the demo GIF
tests/                 unit tests, including a fake LM Studio server
```

## License

Code: MIT. Regulation and statute text: US government work, public domain.
