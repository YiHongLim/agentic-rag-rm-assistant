"""Shared test helper: build tiny text PDFs so tests never depend on the real documents."""
import textwrap

RISK = "Equity allocation must stay within the limit set by the client risk profile for conservative investors."
FEES = "The management fee of the fund is charged annually and shown in the factsheet fee table."
KYC = "KYC reviews must be refreshed periodically and documented for every private banking client."


def make_pdf(path, page_texts):
    """Write a minimal text PDF. One string per page; '' gives a page with no text."""
    n = len(page_texts)
    objs = {
        1: "<< /Type /Catalog /Pages 2 0 R >>",
        2: "<< /Type /Pages /Kids [%s] /Count %d >>"
        % (" ".join(f"{4 + 2 * i} 0 R" for i in range(n)), n),
        3: "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    for i, text in enumerate(page_texts):
        page_id, content_id = 4 + 2 * i, 5 + 2 * i
        lines = textwrap.wrap(text, 60) if text else []
        body = "BT /F1 12 Tf 50 750 Td 14 TL\n"
        for line in lines:
            safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            body += f"({safe}) Tj T*\n"
        body += "ET"
        objs[page_id] = (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        )
        objs[content_id] = f"<< /Length {len(body)} >>\nstream\n{body}\nendstream"

    out = b"%PDF-1.4\n"
    offsets = {}
    for num in sorted(objs):
        offsets[num] = len(out)
        out += f"{num} 0 obj\n{objs[num]}\nendobj\n".encode("latin-1")
    xref_at = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for num in sorted(objs):
        out += f"{offsets[num]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n".encode()
    path.write_bytes(out)
    return path
