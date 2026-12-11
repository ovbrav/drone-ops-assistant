# drone-ops-assistant

A drone operations assistant that runs **entirely on my Mac Studio**. Ask it about FAA drone rules or
about my own drone projects and it answers in plain English with a citation for every claim, like
`[2] 14 CFR 107.29`. It also checks a planned flight against Part 107 and Remote ID and says
GO / NO-GO with the rule behind each problem.

No cloud API: a local LLM in [LM Studio](https://lmstudio.ai) writes the answers, a local embedding
model does the search, and nothing leaves the machine.

<!-- demo GIF and results are filled in after the benchmark run on the Mac -->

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

## Measuring it honestly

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
