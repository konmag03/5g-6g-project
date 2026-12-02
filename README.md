# Arclight

**A browser-based serious game for studying how people use AI advice when making decisions.**
Built as the experimental instrument for a thesis in Human–AI Interaction at the Department of Computer Engineering and Informatics, University of Patras.

<!-- Add 2–3 screenshots here, e.g. ![Decision screen](docs/img/decision-screen.png) -->

## What it is

Participants play through a branching story. At key moments they face a decision, receive advice from an AI assistant, and make a final choice. The game records what each participant chose and when, so the thesis can analyse how AI advice shapes human judgment.

The game is a complete research pipeline, not just a front end:

| Layer | What it does |
|---|---|
| **Game client** | Vanilla HTML/CSS/JavaScript (ES modules), no runtime dependencies. A state machine drives consent, questionnaires, the story, and debriefing. |
| **Content engine** | Branching story with 31 dilemma entries and 20,331 possible paths, validated automatically before every release. |
| **Backend** | Supabase (PostgreSQL) with a write-ahead queue in the client, so no response is lost on a flaky connection. |
| **Analysis** | Python (pandas, numpy, scipy) scoring pipeline with an equivalent R model, kept separate from the public client. |
| **Hosting** | Netlify, publishing only the files the game needs, with a strict Content Security Policy and security headers. |
| **Operations** | GitHub Actions keep-alive for the database; checklists and a data dictionary for the study. |

## Engineering highlights

- **Research-grade data integrity:** progress survives page refresh without duplicate rows, participant codes come from a database registry, and an integrity report flags incomplete or invalid runs before analysis.
- **Ethics and privacy by design:** informed consent, withdrawal with data deletion, and a debriefing screen are part of the flow. Participant data and the scoring key are excluded from version control and from hosting.
- **No answer leakage:** the code shipped to the browser contains no scoring information; scoring happens offline from the logged choices.
- **Tested:** path-exhaustive content checks (every story path is played), unit tests for the engine and story parser, and simulated-participant tests for the analysis code.
- **Greek-language UI** for the participant experience.

## Tech stack

JavaScript (ES modules) · HTML/CSS · Supabase / PostgreSQL · Python · R · Netlify · GitHub Actions

## Repository layout

```
index.html, style.css   single-page app
js/                     game engine (state machine, UI, logging client, content loader)
data/                   dilemma and screen content (JSON)
assets/                 backgrounds
analysis/               scoring and statistics (Python, R) with tests
tools/                  content validation and test scripts (Node)
docs/                   database setup, data dictionary, test checklist
netlify.toml            hosting and security headers
```

## Running locally

The game loads JSON with `fetch()`, so it needs a local web server (it does not work from `file://`):

```bash
python3 -m http.server 8000   # then open http://localhost:8000/
```

Configuration lives in `js/config.js`. Connecting your own backend requires a Supabase project set up with the SQL in `docs/` (see `docs/supabase-setup.md`).

### Tests

```bash
node tools/check-paths.mjs        # plays all story paths
node tools/check-choices.mjs      # checks that answer options are neutral
node tools/test-story-format.mjs
node tools/test-engine.mjs
python3 -m pytest analysis
```

## Limitations

- Designed for desktop screens; not yet tested on real Safari or mobile devices.
- The database tests ran against a local PostgreSQL with a PostgREST emulation rather than the live project.
- One scale (trust items) is an unvalidated Greek adaptation.

## Author

Konstantina Magalou — University of Patras, CEID
Supervisor: Michael Xenos
