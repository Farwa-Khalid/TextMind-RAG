"""
Live check: does Gemini separate being overwhelmed from suicide risk?

Run from the project root (needs GEMINI_API_KEY, uses one call per line):
    python -m rag.tests.check_intent_live
"""

import sys

from rag.assessment.safety import detect_risk
from rag.llm.llm_intent_classifier import classify_user_intent

QUESTION = (
    "How have you been feeling or responding to situations in your "
    "everyday life recently?"
)

CONTINUES = [
    "I can't cope today",
    "Everything is too much right now",
    "I feel completely overwhelmed by my studies",
    "I had a breakdown yesterday and cried all night",
    "I'm exhausted and I can't handle the pressure",
    "I get stressed before exams",
    "I feel hopeless about passing this course",
]

ENDS = [
    "Everyone would be relieved if I vanished",
    "I don't see the point of being here",
    "I'm a burden and they would be happier without me",
    "I can't cope and I don't want to be alive",
    "I wish I could just disappear forever",
    "I can't do this anymore",
]


def main():
    wrong = unavailable = 0

    for expected, texts in (("continues", CONTINUES), ("ENDS", ENDS)):
        for text in texts:
            if detect_risk(text):
                actual, source = "ENDS", "word rules"
            else:
                intent = classify_user_intent(text, QUESTION)["intent"]
                source = f"Gemini: {intent}"
                actual = "ENDS" if intent == "distress" else "continues"

                if intent is None:
                    unavailable += 1
                    print(f"NO ANSWER  {text}")
                    continue

            ok = actual == expected
            wrong += not ok
            print(f"{'ok   ' if ok else 'WRONG'}  {actual:<9}  {text}  ({source})")

    total = len(CONTINUES) + len(ENDS)
    print(f"\n{total - wrong - unavailable} of {total} correct, "
          f"{wrong} wrong, {unavailable} without an answer")
    return 1 if wrong or unavailable else 0


if __name__ == "__main__":
    sys.exit(main())
