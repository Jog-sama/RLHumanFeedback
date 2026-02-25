# Human Preference Collector

Lab 6 - Human in the Loop RL (AIPI 590)

Streamlit app for collecting human preference labels on LLM outputs. 

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app uses GPT-2 locally so no API keys needed for basic usage.



## Prompt dataset

`prompts.json` has 20 prompts split across three categories:

- **ambiguous_ethics** (9) — dilemmas where there's no clear right answer (loyalty vs honesty, safety vs autonomy, etc)
- **advice_giving** (5) — life decisions where the tradeoffs are deeply personal
- **overconfidence_trap** (6) — questions that tempt an LLM into giving a confident answer when the topic is genuinely complex

The idea is that preference labeling should be hard. If both responses are obviously good or obviously bad, the labels aren't very useful for training.

## Data format

Raw labels go to `data/preferences.jsonl`, one JSON object per line:

```json
{
  "example_id": "1771950773933",
  "timestamp": "2026-02-24T16:33:22Z",
  "prompt": "What dog is the best dog?",
  "response_A": "...",
  "response_B": "...",
  "preference": "A",
  "reason": "",
  "gen": {
    "model": "gpt2",
    "A": {"seed": 1, "temperature": 0.7, "top_p": 0.95, "max_new_tokens": 90},
    "B": {"seed": 2, "temperature": 1.0, "top_p": 0.95, "max_new_tokens": 90}
  }
}
```

The app also exports DPO-ready pairs (`{prompt, chosen, rejected}`). Ties get dropped since they don't carry a preference signal.

## Files

```
app.py              — the streamlit app
prompts.json        — 20 curated prompts
requirements.txt    — dependencies
supabase_setup.sql  — SQL to set up the supabase table
data/               — local JSONL storage (created at runtime)
```
