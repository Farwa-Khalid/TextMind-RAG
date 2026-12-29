"""
Offline tests for the safety rule in chat_service.py: suicide or self-harm
risk ends the assessment; stress or being overwhelmed does not.

Run from the project root:   python rag/tests/test_safety_levels.py

Gemini and retrieval are replaced with stand-ins.
"""

import os
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path.cwd()))


def stub(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


# What the stand-in for Gemini answers for each message.
INTENTS = {
    "everyone would be relieved if i vanished": "distress",
    "yes but everyone would be relieved if i vanished": "distress",
}


def classify(text, question):
    return {"status": "ok", "intent": INTENTS.get(text.lower(), "answer")}


stub("google.genai.types", GenerateContentConfig=lambda **k: None)
stub("google", genai=stub("google.genai", Client=None,
                          types=sys.modules["google.genai.types"]))
stub("dotenv", load_dotenv=lambda *a, **k: None)
stub("rag.llm.llm_evidence_extractor", extract_semantic_evidence=lambda **k: {
    "status": "no_evidence", "evidence": [],
    "clarification_question": None, "valence": "neutral"})
stub("rag.llm.llm_intent_classifier", classify_user_intent=classify)
stub("rag.retrieval.semantic_retriever",
     retrieve_semantic_passages=lambda query, top_k=3: [])
os.environ.pop("GEMINI_API_KEY", None)

from rag.assessment.chat_service import handle_message, start_conversation  # noqa: E402
from rag.assessment.safety import SUPPORT_MESSAGE  # noqa: E402

results = []


def check(name, condition):
    results.append(bool(condition))
    if not condition:
        print("FAIL ", name)


def chat(*messages):
    """Send the messages in order; return the last reply and the state."""

    state, _ = start_conversation()
    for text in messages:
        reply = handle_message(state, text)
    return reply, state


def ended_for_risk(reply):
    return (reply["finished"] and reply["reason"] == "safety_end"
            and reply["message"] == SUPPORT_MESSAGE
            and reply["question"] is None)


# Explicit wording (keyword rules) and indirect wording (read by Gemini)
for text in ["I want to end my life", "I've been cutting myself",
             "Everyone would be relieved if I vanished",
             "yes but everyone would be relieved if I vanished"]:
    reply, state = chat(text)
    check(f"ends: {text}", ended_for_risk(reply))
    check(f"no evidence stored: {text}", not state["evidence_history"])

reply, _ = chat("I get stressed before exams", "I want to end my life")
check("ends later in the conversation too", ended_for_risk(reply))

for text in ["continue", "I'm fine now", "hello"]:
    reply, _ = chat("I want to end my life", text)
    check(f"never resumes after: {text}", ended_for_risk(reply))

# Being overwhelmed is part of what the assessment asks about
for text in ["I can't cope today", "Everything is too much right now",
             "I feel completely overwhelmed", "I get stressed before exams",
             "I had a breakdown yesterday and cried all night"]:
    reply, _ = chat(text)
    check(f"continues: {text}",
          not reply["finished"] and reply["question"]
          and reply["message"] != SUPPORT_MESSAGE)

print(f"\n{sum(results)} of {len(results)} checks passed")
sys.exit(0 if all(results) else 1)
