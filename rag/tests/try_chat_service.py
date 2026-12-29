"""
Interactive test of the web flow (chat_service.py), including the safety end.

Run from the project root:
    python -m rag.tests.try_chat_service
"""

from rag.assessment import chat_service


def show(reply):
    print("-" * 60)
    if reply["message"]:
        print(reply["message"])
    if reply["question"]:
        print("\nBOT:", reply["question"])
    if reply["finished"]:
        print(f"\n[FINISHED - reason: {reply['reason']}]")


def main():
    state, opening = chat_service.start_conversation()
    print("Type 'quit' to close this test.\n")
    print("BOT:", opening)

    while True:
        text = input("\n> ")
        if text.strip().lower() == "quit":
            break

        reply = chat_service.handle_message(state, text)
        show(reply)

        if reply["finished"]:
            break


if __name__ == "__main__":
    main()