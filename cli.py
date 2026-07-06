#!/usr/bin/env python3
"""Terminal chat client for SupportGenie (no browser required)."""
import json

from supportgenie.agent import VALID_SEVERITIES, SupportGenieAgent


def prompt_for_ticket(agent):
    print("Please enter the following details:")
    title = input("  Title: ").strip()
    while True:
        severity = input(f"  Severity {VALID_SEVERITIES}: ").strip().title()
        if severity in VALID_SEVERITIES:
            break
        print(f"  Please enter one of {VALID_SEVERITIES}.")
    summary = input("  Summary: ").strip()
    return agent.open_ticket(title, severity, summary)


def main():
    agent = SupportGenieAgent()
    print(f"SupportGenie ready. LLM: {agent.llm_backend}")
    print('Ask a support question, or say "create a ticket". Type "quit" to exit.\n')

    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not message:
            continue
        if message.lower() in {"quit", "exit"}:
            break

        turn = agent.chat(message)
        if turn.needs_ticket_form:
            turn = prompt_for_ticket(agent)
        print(f"SupportGenie: {turn.content}")
        if turn.citations:
            sources = ", ".join(f"[{c['id']}] {c['title']}" for c in turn.citations)
            print(f"Sources: {sources}")
        if turn.ticket:
            print(json.dumps(turn.ticket, indent=2))
        print()


if __name__ == "__main__":
    main()
