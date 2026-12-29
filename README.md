# RAG-Based Adaptive Neuroticism Assessment

An adaptive chatbot that holds a natural conversation and gradually collects behavioural evidence related to neuroticism, such as how often someone worries, how long it lasts, and whether they can stop it.

It was built as a Final Year Project and is part of the TextMind platform.

> **Research use only.** This is not a clinical or diagnostic tool. The chatbot collects behavioural evidence. It never diagnoses anyone and never changes the platform's separate ML neuroticism prediction.

## Contents

- [How It Works](#how-it-works)
- [Design Rules](#design-rules)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Run](#run)
- [Tests](#tests)
- [Evaluation](#evaluation)
- [Known Limitations](#known-limitations)

---

## How It Works

```text
User message
     │
     ▼
Safety and intent check ──► Suicide or self-harm risk: support message, then end
     │                 └──► Wish to stop: end the conversation
     ▼
Evidence extraction (Gemini + code safeguards)
     │
     ▼
Assessment state (known / unknown / uncertain)
     │
     ▼
Adaptive controller (what is still missing?)
     │
     ▼
RAG retrieval (background from the knowledge base)
     │
     ▼
Question generation ──► Next question
```

1. **Safety and intent check.** Simple rules run first. If none match, Gemini reads the meaning of the reply and looks for:
   - a wish to stop
   - frustration
   - a denial, such as "I don't worry" or "there is nothing bothering me"
   - signs of suicide or self-harm risk

   Suicide or self-harm risk ends the assessment with a support message, and it is never resumed. No score is shown. Being stressed or overwhelmed does not end it, because that is what the assessment asks about. A denial of worry is stored as `worry: false` and never creates other evidence.

2. **Evidence extraction.** Gemini reads the message together with the conversation and returns structured evidence. Each item has a construct, an attribute, a value, the person's own supporting words, and a state. Code safeguards then check the result:
   - The quote must really appear in the message.
   - Hedged answers, such as "I guess", become `uncertain`.
   - One normal bad event is not treated as a pattern.

3. **Assessment state.** The evidence is stored in one of three states:

   | State | Meaning |
   | --- | --- |
   | `known` | Supported by the person's own words |
   | `unknown` | Not mentioned yet |
   | `uncertain` | The person was unsure or gave a hedged answer |

4. **Adaptive controller.** It looks at the state and chooses what is still missing.

5. **RAG retrieval.** The retriever searches the research knowledge base for passages about the missing item. These passages are background for the question writer, never proof that the person has a trait.

6. **Question generation.** Gemini writes one natural follow-up question. If the question is off target or repeated, or Gemini is unavailable, a reviewed fallback question is used.

If nothing relevant is found, the chatbot continues with a natural open question. After three open questions in a row, it asks whether the person wants to continue or stop. **RAG supports the conversation; it never limits the chatbot's ability to talk.**

---

## Design Rules

1. The knowledge base explains what an attribute means. It is never evidence about the person.
2. Missing or ambiguous information is never confirmed evidence.
3. Behavioural evidence is kept separate from the ML prediction.
4. Negative thinking alone is not neuroticism, and one normal bad event is not a pattern.
5. Every known value needs the person's own words as support.
6. Known, unknown, and uncertain stay separate states.

---

## Project Structure

```text
RAG-Neuroticism/
├── ml_api.py                        # Flask API (port 5000): chatbot and platform ML routes
├── requirements.txt
├── README.md
│
├── rag/
│   ├── assessment/                  # Conversation and assessment logic
│   │   ├── chat_service.py          # API entry points: start_conversation(), handle_message()
│   │   ├── conversation_engine.py   # Runs one conversation turn end to end
│   │   ├── adaptive_controller.py   # Chooses the next objective from what is missing
│   │   ├── assessment_state.py      # Stores evidence as known / unknown / uncertain
│   │   ├── conversation_rules.py    # Stop, denial, and frustration wording rules
│   │   └── safety.py                # Distress detection and the support message
│   │
│   ├── llm/                         # Gemini integration
│   │   ├── gemini_retry.py          # Retries twice when Gemini is busy (503, 429, timeouts)
│   │   ├── llm_evidence_extractor.py  # Turns a reply into structured evidence
│   │   ├── llm_intent_classifier.py   # Detects stop, frustration, no concerns, and distress
│   │   └── llm_question_generator.py  # Writes and checks questions; reviewed fallbacks
│   │
│   ├── retrieval/                   # RAG search
│   │   ├── knowledge_retriever.py   # Loads the knowledge files
│   │   ├── passage_retriever.py     # Splits files into passages
│   │   ├── passage_filter.py        # Keeps chatbot-design text out of the search index
│   │   ├── query_builder.py         # Combines objective (weight 0.8) and the user's words
│   │   └── semantic_retriever.py    # MPNet embedding search
│   │
│   ├── knowledge_base/              # Ten research documents
│   ├── behavioral_schema/           # Definitions of constructs and attributes
│   ├── sources/sources.json         # Source list for the knowledge base
│   │
│   ├── evaluation/                  # Reproducible measurements
│   │   ├── data/                    # Retrieval and extraction test cases
│   │   ├── metrics.py               # Scoring functions
│   │   ├── run_baseline.py          # Runs the measurements
│   │   ├── audits/                  # Audit scripts
│   │   ├── results/                 # Timestamped runs; history/ holds earlier ones
│   │   └── kb_gap_template.md       # Layout for new knowledge files
│   │
│   └── tests/                       # Automated checks
│
├── archive/                         # Kept for history, not used at runtime
│   ├── old_tests/                   # 18 early tests, replaced by the current ones
│   ├── legacy/                      # First keyword evidence extractor and its audit
│   └── one_time_scripts/            # Scripts that were run once
│
└── neuroticism_module/              # NOT in this repository (see "Add the embedder")
```

---

## Setup

These commands are for Windows PowerShell.

### 1. Install the dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Add your Gemini key

Create a `.env` file in the project root. **Never commit this file.**

```text
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 3. Add the embedder

Retrieval loads a local MPNet model from this folder:

```text
neuroticism_module/mpnet_embedder/mpnet_embedder
```

The model file is about 438 MB, so it is not stored on GitHub. In the platform's main repository, the folder sits next to `rag/`. To run this repository on its own, copy the folder to the project root.

---

## Run

### Chat in the terminal

```powershell
python -m rag.tests.test_adaptive_conversation
```

### Start the API

```powershell
python ml_api.py
```

The API also needs the platform's emotion, sentiment, toxicity, neuroticism, and explainability modules, which are in the main repository.

| Route | Request body | Returns |
| --- | --- | --- |
| `POST /api/chatbot/start` | None | `conversation_id` and the opening question |
| `POST /api/chatbot/message` | `conversation_id`, `message` | The next question, or the final result when finished |

When the conversation finishes, `phase` is `assessment_complete`. If it ended because of suicide or self-harm risk, `safety_pause` is `true` and `result` is `null`. See `rag/tests/test_api.py` for the exact response shapes.

---

## Tests

All tests run offline with stand-in modules, so no API key or model is needed. Run them from the project root.

| Command | What it checks |
| --- | --- |
| `python rag/tests/test_step1.py` | Stop and denial rules, safety, repeated questions, fallbacks |
| `python rag/tests/test_frustration.py` | The "continue or stop?" flow |
| `python rag/tests/test_step2.py` | Gemini evidence reading, positive and neutral replies |
| `python rag/tests/test_step3.py` | Retrieval, weights, question checks, open questions |
| `python rag/tests/test_step4.py` | Evaluation scoring functions |
| `python rag/tests/test_bugfix.py` | Hedged answers, duplicate evidence, approximate numbers, prompt rules |
| `python rag/tests/test_api.py` | API routes |
| `python rag/tests/test_step10.py` | "Nothing bothering me" replies read by meaning |
| `python rag/tests/test_step11.py` | Gemini retry and the clean ending after "I told you already" |
| `python rag/tests/test_safety_levels.py` | Ending for suicide or self-harm risk, and continuing when someone is overwhelmed |
| `python rag/evaluation/audits/audit_conversation.py` | Conversation control audit (21 checks) |

Several tests also have a live mode (`--live`) that calls the real Gemini API.

---

## Evaluation

`run_baseline.py` measures the system on a fixed set of test cases:

| Command | Measures | Cases |
| --- | --- | --- |
| `python rag/evaluation/run_baseline.py retrieval` | Whether the right passages are found | 55 |
| `python rag/evaluation/run_baseline.py extraction` | Whether evidence is read correctly | 38 |
| `python rag/evaluation/run_baseline.py questions` | Generated follow-up questions | 40 |
| `python rag/evaluation/run_baseline.py weights` | Objective and user-text weighting in retrieval | - |

Results are saved with a timestamp in `rag/evaluation/results/`.

### Saved results

| Measure | 2 Dec 2026 | 3 Dec 2026 |
| --- | --- | --- |
| Retrieval: right passage in top 3 (42 queries) | 76% | 76% |
| Retrieval: right passage in top 5 (42 queries) | 83% | 88% |
| Extraction: precision | 0.42 | 0.53 |
| Extraction: recall | 0.96 | 0.91 |
| Extraction: F1 | 0.58 | 0.67 |
| Evidence wrongly found where there was none | 15% | 0% |

The 3 December extraction run scored 36 of the 38 cases because two Gemini calls failed. Both runs were made before the stress vulnerability and negative self-evaluation documents were added. The test sets are small, so these numbers show direction and are not final proof.

---

## Known Limitations

- **Over-extraction:** the system finds most of the expected evidence but also records extra items, which is why precision is lower than recall.
- **Everyday wording:** retrieval misses some phrases, such as "Tiny things set me off".
- **New documents not measured:** the evaluation has not been repeated since the two newest knowledge files were added.
- **Safety review needed:** a supervisor or professional must review the safety flow and support contact details before real participants use the chatbot.
- **API usage:** each reply uses about three Gemini calls. A busy Gemini is retried twice before a fallback is used.
- **Memory:** conversations are held in memory and are not cleaned up automatically.
