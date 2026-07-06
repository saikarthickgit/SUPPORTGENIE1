#!/usr/bin/env python3
"""Terminal chat client for SupportGenie (no browser required)."""
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from supportgenie.agent import SupportGenieAgent  # noqa: E402

KB_PATH = Path(__file__).parent / "data" / "kb_seed" / "support_kb.json"


def main():
    agent = SupportGenieAgent(KB_PATH)
    thread_id = str(uuid.uuid4())
    print(f"SupportGenie ready. LLM backend: {agent.llm_backend} | Retrieval: {agent.retrieval_mode}")
    print(
        "Type a support question, or: 'open a ticket ...', 'escalate it', "
        "'resolve it', 'reopen it', 'delete it', 'list tickets' / 'quit'.\n"
    )

    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not message:
            continue
        if message.lower() in {"quit", "exit"}:
            break

        turn = agent.chat(message, thread_id=thread_id)
        print(f"SupportGenie: {turn.content}")
        if turn.ticket:
            print(json.dumps(turn.ticket, indent=2))
        if turn.tickets:
            print(json.dumps(turn.tickets, indent=2))
        print()


if __name__ == "__main__":
    main()
