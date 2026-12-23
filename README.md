# SchemaShift

[Watch the demo](https://jayeskumar.github.io/SchemaShift/)

A local replay showing how the SQL agent recovers after a column changes. Created with Codex.

A controlled SQL failure lab. Python 3.11, CPU only. Install the pinned Sentry SDK and PyTorch with `python -m pip install -r requirements.txt`. Run `python agent.py` in this directory. The local transport captures SDK envelopes in memory and saves a summary in local.json. No hosted inference or external database is used.

The local model is a supervised GRU with a 24-dimensional hidden state. It receives a short English question plus an observation and predicts one of seven action tokens. The executor maps that token to fixed, read-only SQL. It never runs generated text. Each episode stops at the first answer or after four calls. The synthetic data is in cents.

For a live run, configure SENTRY_DSN for a personal Python project outside the repository. Run `python agent.py --send` once. This sends 24 synthetic runs via the Sentry SDK and writes live.json. Verify dashboard ingestion separately. Keep the DSN and any private dashboard URLs out of submissions. Screenshots must come from the real service.

The six utterances are regression examples, including one used in development. Training examples use related vocabulary. This is a debugging experiment, not a test of broad language understanding. The model only handles the supplied task family and two schema versions.

![Demonstration of SchemaShift](preview.png)

## A query can succeed and still drop an order

Run `python coverage_guard.py` with Python 3.11 or later. This separate SQLite experiment tests the gross and net tools during a migration. The old and new columns are explicitly defined to represent the same amount in cents. One missing amount silently drops 2,900 cents from net revenue. The guard compares the number of non-null expressions with the row count, checks the overlapping prices for disagreement and only uses a complete replacement. It withholds an answer for inconsistent amounts or insufficient coverage. No hosted service or training is needed. The demo includes all four recorded outcomes. The original 24 agent runs and Sentry trace are unchanged.
