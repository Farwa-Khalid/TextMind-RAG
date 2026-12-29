"""
Web-facing wrapper around the conversation engine.

ml_api.py calls these two functions. All conversation decisions are made
by rag/assessment/conversation_engine.py:

    Gemini reads every reply (with the conversation history)
    -> the assessment state is updated
    -> the adaptive controller chooses what is still missing
    -> RAG supplies background passages for that objective
    -> Gemini writes the next question

If no evidence or no passages are found, Gemini still asks an open
question. Retrieval supports the conversation and never blocks it.

Safety (see rag/assessment/safety.py):
    Suicide or self-harm risk ENDS the assessment. The support message
    stays on screen and the assessment is never resumed. Being stressed
    or overwhelmed does not end or pause it.
"""

import logging
from copy import deepcopy

from rag.assessment.assessment_state import create_assessment_state
from rag.assessment.conversation_engine import (
    OPENING_QUESTION,
    assistant_turn,
    ensure_conversation_fields,
    process_user_response,
)
from rag.assessment.conversation_rules import normalize_text
from rag.assessment.safety import SUPPORT_MESSAGE

logger = logging.getLogger(__name__)

DEFAULT_ACKNOWLEDGEMENT = "Thank you for sharing that."
FALLBACK_QUESTION = "Could you tell me a little more about that?"
EMPTY_MESSAGE_REPLY = "It looks like your message was empty."
NO_WORDS_REPLY = (
    "I couldn't find any words in your message. "
    "Could you answer in a few words?"
)
ERROR_MESSAGE = (
    "Sorry, something went wrong while processing your answer. "
    "Could you please send it again?"
)
DEFAULT_CLOSING = "Thank you. We have finished the assessment."
FINISHED_MESSAGE = "This assessment has finished. Thank you."

# Read the role label from the engine itself, so this file never
# drifts from it (e.g. "Assistant" vs "assistant").
ASSISTANT_ROLE = assistant_turn(OPENING_QUESTION).get("role", "Assistant")

# Conversation fields (CONVERSATION_DEFAULTS) are defined once, in
# conversation_engine.py, and added by ensure_conversation_fields().


# ============================================================
# Helpers
# ============================================================

# It's a defensive filter that accepts only well-formed, non-empty chatbot messages from the history,
# so the system can reliably find the last question asked without crashing on bad data.
def _is_assistant_turn(turn):
    return bool(
        isinstance(turn, dict)
        and turn.get("role") == ASSISTANT_ROLE
        and isinstance(turn.get("text"), str)
        and turn["text"].strip()
    )

# It gives the extractor the most recent chatbot message, falling back to the opening question,
# so short answers like 'every day' are understood in context and linked to the right evidence attribute.
def _last_question(conversation):
    """Return the most recent thing the chatbot asked."""

    for turn in reversed(conversation.get("history") or []):
        if _is_assistant_turn(turn):
            return turn["text"]

    return OPENING_QUESTION

# It's a single response builder that gives every chatbot reply the same structure
# (status flags, reason, display message and next question),
# so the API and frontend can handle every turn the same way
def _response(finished=False, reason=None,
              message=None, question=None):
    return {
        "finished": finished,
        "reason": reason,
        "message": message,
        "question": question,
    }


# ============================================================
# Safety
# ============================================================

# Suicide or self-harm risk: the assessment is over and is never resumed.
# The support message stays as the closing message, so it is shown again
# if the person writes anything else.
def _end_for_safety(conversation, message=SUPPORT_MESSAGE):
    """End the assessment and show the support message."""

    conversation["last_objective"] = None
    conversation["awaiting_continue_confirmation"] = False
    conversation["finished"] = True
    conversation["termination_reason"] = "safety_end"
    conversation["closing_message"] = message

    return _response(
        finished=True,
        reason="safety_end",
        message=message,
    )


# ============================================================
# Public API
# ============================================================

def start_conversation():
    """Return (state, opening_question)."""

    state = create_assessment_state()
    conversation = ensure_conversation_fields(state)

    conversation["history"] = [assistant_turn(OPENING_QUESTION)]

    return state, OPENING_QUESTION


def handle_message(state, text):
    """
    Process one user message.

    Args:
        state: the assessment state.
        text:  the user's message.

    Returns a dict:
        finished     True when the assessment is over (disable input)
        reason       termination reason, or None ("safety_end" when it
                     ended because of suicide or self-harm risk)
        message      acknowledgement, support or closing text
        question     the next thing the chatbot asks, or None
    """

    conversation = ensure_conversation_fields(state)

    # --------------------------------------------------------
    # 1. Already finished
    # --------------------------------------------------------
    if conversation.get("finished"):
        return _response(
            finished=True,
            reason=conversation.get("termination_reason"),
            message=conversation.get("closing_message") or FINISHED_MESSAGE,
        )

    # --------------------------------------------------------
    # 2. Empty message: do not call the engine
    # --------------------------------------------------------
    if not isinstance(text, str) or not text.strip():
        return _response(
            message=EMPTY_MESSAGE_REPLY,
            question=_last_question(conversation),
        )

    # Punctuation or symbols alone (";", "...") carry nothing to analyse:
    # do not call Gemini, count a turn or store it as an answer.
    # normalize_text() keeps letters of every script and numbers.
    if not normalize_text(text):
        return _response(
            message=NO_WORDS_REPLY,
            question=_last_question(conversation),
        )

    # --------------------------------------------------------
    # 3. Run the engine, rolling back on failure
    # --------------------------------------------------------
    snapshot = deepcopy(state)

    history = conversation["history"]
    seen = len(history)
    conversation["outbox"] = []

    try:
        result = process_user_response(state, text)

    except Exception:
        logger.exception("Conversation engine failed; state rolled back.")

        state.clear()
        state.update(snapshot)

        return _response(
            message=ERROR_MESSAGE,
            question=_last_question(state["conversation"]),
        )

    # Re-read: the engine may have replaced these objects.
    conversation = state["conversation"]

    notices = [
        notice
        for notice in conversation.get("outbox", [])
        if isinstance(notice, str) and notice.strip()
    ]
    questions = [
        turn["text"]
        for turn in (conversation.get("history") or [])[seen:]
        if _is_assistant_turn(turn)
    ]

    # --------------------------------------------------------
    # 4. The conversation ended
    # --------------------------------------------------------
    if result is None:

        reason = conversation.get("termination_reason")

        # Suicide or self-harm risk: finished, with the support message.
        if reason == "safety_end":
            return _end_for_safety(conversation)

        conversation["finished"] = True

        closing = " ".join(notices + questions) or DEFAULT_CLOSING
        conversation["closing_message"] = closing

        return _response(
            finished=True,
            reason=reason,
            message=closing,
        )

    # --------------------------------------------------------
    # 5. The conversation continues
    # --------------------------------------------------------

    # No question was generated: ask the fallback question and save
    # it to history, so the engine knows what the user is answering.
    if not questions:
        conversation.setdefault("history", []).append(
            assistant_turn(FALLBACK_QUESTION)
        )
        questions = [FALLBACK_QUESTION]

    message_parts = notices + questions[:-1]

    return _response(
        message=" ".join(message_parts) or DEFAULT_ACKNOWLEDGEMENT,
        question=questions[-1],
    )