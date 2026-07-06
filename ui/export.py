"""Export helpers: tickets -> CSV / JSON / PDF bytes, for st.download_button."""
from __future__ import annotations

import io
import json


def to_csv_bytes(tickets: list[dict]) -> bytes:
    import pandas as pd

    if not tickets:
        return b""
    df = pd.DataFrame(tickets)
    # Flatten list/dict columns so the CSV stays readable.
    for col in ("tags",):
        if col in df.columns:
            df[col] = df[col].apply(lambda v: ", ".join(v) if isinstance(v, list) else v)
    for col in ("activity", "notes"):
        if col in df.columns:
            df[col] = df[col].apply(lambda v: len(v) if isinstance(v, list) else 0)
    return df.to_csv(index=False).encode("utf-8")


def to_json_bytes(tickets: list[dict]) -> bytes:
    return json.dumps(tickets, indent=2).encode("utf-8")


def to_pdf_bytes(tickets: list[dict], title: str = "Ticket Export") -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(letter))
    styles = getSampleStyleSheet()
    elements = [Paragraph(title, styles["Title"]), Spacer(1, 12)]

    columns = ["ticket_id", "title", "priority", "status", "category", "assigned_agent", "created_at"]
    header = ["ID", "Title", "Priority", "Status", "Category", "Agent", "Created"]
    rows = [header]
    for t in tickets:
        rows.append([str(t.get(c, ""))[:40] for c in columns])

    table = Table(rows, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E212C")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#F3F4F6")]),
            ]
        )
    )
    elements.append(table)
    doc.build(elements)
    return buffer.getvalue()
