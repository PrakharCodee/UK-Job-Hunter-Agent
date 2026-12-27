from __future__ import annotations

import html
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESUME_ML_TXT = BASE_DIR / "resume_ml.txt"
OUTPUT_PDF = BASE_DIR / "reports" / "Prakhar_Sharma_ML_AI_CV.pdf"

PROJECT_LINKS = {
    "AstraVeda": ("astraveda.uk", "https://astraveda.uk/"),
    "Event-Driven UK Job-Search": ("GitHub", "https://github.com/PrakharCodee/UK-Job-Hunter-Agent"),
    "ResearchGPT": ("GitHub", "https://github.com/PrakharCodee/Research-gpt"),
    "Deep Learning Optimizer Benchmark": ("Hugging Face", "https://huggingface.co/PrakharCodee/Cifar_Benchmark"),
    "UK FCA Consumer Duty Redress Analysis": ("GitHub", "https://github.com/PrakharCodee/FCA-Consumer-Duty"),
}

METRIC_PATTERNS = (
    r"\b1\.5\s+years\b",
    r"\b25%(?=\s|[.,;:)]|$)",
    r"\b7-day\b",
    r"\b8\s+data\s+feeds\b",
    r"\b30%(?=\s|[.,;:)]|$)",
    r"\b6\s+hours/week\b",
    r"\b5\s+operational\s+feeds\b",
    r"\b45%(?=\s|[.,;:)]|$)",
    r"\b15\s+manufacturing\s+defect\s+cases\b",
    r"\b30\s+repeat\s+issues\b",
    r"\b15\s+hours\b",
    r"\b3-provider\s+model\s+failover\b",
    r"\b7-worker\b",
    r"\b24/7\b",
    r"\b4,900\+\s+UK\s+jobs/week\b",
    r"\b80\+\s+direct\s+ATS\s+boards\b",
    r"\b1,050-resume\b",
    r"\b2-way\b",
    r"\b94\.7%(?=\s|[.,;:)]|$)",
    r"\b22-model\b",
    r"\b103\s+automated\s+tests\b",
    r"\b10\s+student\s+reps\b",
    r"\b1,000\s+CS\s+students\b",
    r"\b15\s+student\s+feedback\s+surveys\b",
    r"\b5\s+new\s+GPU\s+virtual\s+machines\b",
)


def _bold_metrics(text: str) -> str:
    escaped = html.escape(text)
    for pat in METRIC_PATTERNS:
        escaped = re.sub(pat, lambda m: f"<b>{m.group(0)}</b>", escaped)
    return escaped


def _parse_resume_ml(raw: str) -> dict:
    lines = [l.rstrip() for l in raw.splitlines()]
    sections: dict[str, list[str]] = {}
    header_lines: list[str] = []
    cur: str | None = None
    known = {
        "PROFILE",
        "AREAS OF EXPERTISE",
        "PROFESSIONAL EXPERIENCE",
        "PROJECTS",
        "EDUCATION",
        "LEADERSHIP",
    }
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s in known:
            cur = s
            sections[cur] = []
        elif cur is None:
            header_lines.append(s)
        else:
            sections[cur].append(s)
    return {"header": header_lines, "sections": sections}


def _build_html(data: dict, font_pt: float, line_h: float, margin_v_mm: float) -> str:
    hdr = data["header"]
    sec = data["sections"]
    name = hdr[0] if len(hdr) > 0 else "Prakhar Sharma"
    subtitle = hdr[1] if len(hdr) > 1 else "Junior AI & ML Engineer | Python • PyTorch • LLMs / RAG • FastAPI • Docker"
    loc_line = hdr[2] if len(hdr) > 2 else "Exeter, UK | Open to London / Manchester / Remote | UK Right to Work (No Sponsorship Required)"

    # Profile
    profile_text = " ".join(sec.get("PROFILE", []))

    # Skills
    skills_html = []
    for line in sec.get("AREAS OF EXPERTISE", []):
        if ":" in line:
            k, v = line.split(":", 1)
            skills_html.append(f'<div class="skill-row"><b>{html.escape(k.strip())}:</b> {html.escape(v.strip())}</div>')
        else:
            skills_html.append(f'<div class="skill-row">{html.escape(line)}</div>')

    # Experience
    exp_blocks = []
    exp_lines = sec.get("PROFESSIONAL EXPERIENCE", [])
    i = 0
    while i < len(exp_lines):
        line = exp_lines[i]
        if "|" in line and not line.startswith("-"):
            parts = [p.strip() for p in line.split("|")]
            company_loc = " | ".join(parts[:-1]) if len(parts) >= 2 else line
            dates = parts[-1] if len(parts) >= 2 else ""
            i += 1
            role = ""
            if i < len(exp_lines) and not exp_lines[i].startswith("-") and "|" not in exp_lines[i]:
                role = exp_lines[i]
                i += 1
            bullets = []
            while i < len(exp_lines) and exp_lines[i].startswith("-"):
                bullets.append(exp_lines[i][1:].strip())
                i += 1
            b_html = "".join(f"<li>&#8226;&#160;{_bold_metrics(b)}</li>" for b in bullets)
            exp_blocks.append(
                f'<div class="role-row"><span class="role-company">{html.escape(company_loc)}</span>'
                f'<span class="role-dates">{html.escape(dates)}</span></div>'
                f'<div class="role-title">{html.escape(role)}</div>'
                f"<ul>{b_html}</ul>"
            )
        else:
            i += 1

    # Projects
    proj_blocks = []
    proj_lines = sec.get("PROJECTS", [])
    i = 0
    while i < len(proj_lines):
        line = proj_lines[i]
        if not line.startswith("-"):
            if "|" in line:
                left, stack = [p.strip() for p in line.split("|", 1)]
            else:
                left, stack = line, ""
            # Strip trailing parenthetical like (GitHub), (astraveda.uk), (Hugging Face) and linkify
            clean_title = re.sub(r"\s*\([^)]+\)\s*$", "", left).strip()
            link_html = ""
            for key, (label, url) in PROJECT_LINKS.items():
                if key.lower() in clean_title.lower():
                    link_html = f' | <a href="{html.escape(url)}">{html.escape(label)}</a>'
                    break
            i += 1
            bullets = []
            while i < len(proj_lines) and proj_lines[i].startswith("-"):
                bullets.append(proj_lines[i][1:].strip())
                i += 1
            b_html = "".join(f"<li>&#8226;&#160;{_bold_metrics(b)}</li>" for b in bullets)
            stack_html = f" | {html.escape(stack)}" if stack else ""
            proj_blocks.append(
                f'<div class="proj-block">'
                f'<div class="proj-head"><b>{html.escape(clean_title)}</b>{stack_html}{link_html}</div>'
                f"<ul>{b_html}</ul>"
                f"</div>"
            )
        else:
            i += 1

    # Education
    edu_blocks = []
    edu_lines = sec.get("EDUCATION", [])
    i = 0
    while i < len(edu_lines):
        inst = edu_lines[i]
        deg = edu_lines[i + 1] if (i + 1 < len(edu_lines) and "|" not in edu_lines[i + 1]) else ""
        if deg:
            parts = [p.strip() for p in inst.split("|")]
            inst_loc = " | ".join(parts[:-1]) if len(parts) >= 2 else inst
            dates = parts[-1] if len(parts) >= 2 else ""
            edu_blocks.append(
                f'<div class="edu-row"><span><b>{html.escape(deg)}</b> | {html.escape(inst_loc)}</span>'
                f'<span class="role-dates">{html.escape(dates)}</span></div>'
            )
            i += 2
        else:
            edu_blocks.append(f'<div class="edu-row">{html.escape(inst)}</div>')
            i += 1

    # Leadership
    lead_html = ""
    lead_lines = sec.get("LEADERSHIP", [])
    if lead_lines:
        lead_text = " ".join(lead_lines)
        if ":" in lead_text:
            head, body = lead_text.split(":", 1)
            lead_html = f'<div class="lead-row"><b>{html.escape(head.strip())}:</b> {_bold_metrics(body.strip())}</div>'
        else:
            lead_html = f'<div class="lead-row">{_bold_metrics(lead_text)}</div>'

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{
    size: A4;
    margin: {margin_v_mm}mm 13mm {margin_v_mm}mm 13mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Carlito', 'Calibri', 'Liberation Sans', Arial, sans-serif;
    font-size: {font_pt}pt;
    line-height: {line_h};
    color: #111111;
    margin: 0;
    padding: 0;
  }}
  a {{
    color: #0563c1;
    text-decoration: underline;
  }}
  .header {{
    text-align: center;
    margin-bottom: 5.5pt;
  }}
  .name {{
    font-size: 17.5pt;
    font-weight: 700;
    line-height: 1.15;
    margin: 0;
  }}
  .subtitle {{
    font-size: 9.4pt;
    font-weight: 700;
    letter-spacing: 0.15pt;
    margin: 2pt 0 1.5pt;
  }}
  .contact {{
    font-size: 8.6pt;
    margin: 0;
    line-height: 1.3;
  }}
  .sec-title {{
    font-size: 9.3pt;
    font-weight: 700;
    text-transform: uppercase;
    border-bottom: 0.9pt solid #111111;
    padding-bottom: 1.2pt;
    margin: 6.5pt 0 3.5pt;
  }}
  .summary {{
    margin: 0 0 2pt;
    text-align: left;
  }}
  .skill-row {{
    margin: 1.4pt 0;
  }}
  .role-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-top: 3.2pt;
  }}
  .role-company {{
    font-weight: 700;
  }}
  .role-dates {{
    font-weight: 400;
    white-space: nowrap;
  }}
  .role-title {{
    font-style: italic;
    margin: 0.5pt 0 2pt;
  }}
  ul {{
    list-style: none;
    margin: 1pt 0 3.2pt;
    padding-left: 0;
  }}
  li {{
    margin: 1.4pt 0;
    padding-left: 10pt;
    text-indent: -7pt;
  }}
  .proj-block {{
    margin-bottom: 2.8pt;
  }}
  .proj-head {{
    margin: 1.6pt 0 1pt;
  }}
  .edu-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin: 1.6pt 0;
  }}
  .lead-row {{
    margin: 1.5pt 0 0;
  }}
</style>
</head>
<body>
  <div class="header">
    <div class="name">{html.escape(name)}</div>
    <div class="subtitle">{html.escape(subtitle)}</div>
    <div class="contact">
      {html.escape(loc_line)}
      <br>
      <a href="mailto:prakharsharma.contact@gmail.com">prakharsharma.contact@gmail.com</a> | +44 7818858318 |
      <a href="https://prakharcodee.github.io/">prakharcodee.github.io</a>
      <br>
      <a href="https://github.com/PrakharCodee">github.com/PrakharCodee</a> |
      <a href="https://www.linkedin.com/in/prakhar-sharma-a792b81b8/">linkedin.com/in/prakhar-sharma-a792b81b8</a>
    </div>
  </div>

  <div class="sec-title">Profile</div>
  <p class="summary">{_bold_metrics(profile_text)}</p>

  <div class="sec-title">Areas of Expertise</div>
  {''.join(skills_html)}

  <div class="sec-title">Professional Experience</div>
  {''.join(exp_blocks)}

  <div class="sec-title">Projects</div>
  {''.join(proj_blocks)}

  <div class="sec-title">Education</div>
  {''.join(edu_blocks)}

  <div class="sec-title">Leadership</div>
  {lead_html}
</body>
</html>"""


def main() -> int:
    from weasyprint import HTML  # type: ignore

    raw = RESUME_ML_TXT.read_text(encoding="utf-8")
    data = _parse_resume_ml(raw)
    OUTPUT_PDF.parent.mkdir(parents=True, exist_ok=True)

    def _layout(font_pt: float):
        line_h = round(min(1.42, 1.15 + (font_pt - 7.5) * 0.11), 3)
        margin_v = round(min(11.5, 7.0 + (font_pt - 7.5) * 1.4), 2)
        doc_html = _build_html(data, font_pt=round(font_pt, 2), line_h=line_h, margin_v_mm=margin_v)
        return HTML(string=doc_html).render()

    lo, hi = 7.5, 10.6
    best_doc = None
    best_pt = lo
    doc_hi = _layout(hi)
    if len(doc_hi.pages) <= 1:
        best_doc, best_pt = doc_hi, hi
    else:
        for _ in range(7):
            mid = (lo + hi) / 2
            doc_mid = _layout(mid)
            if len(doc_mid.pages) <= 1:
                best_doc, best_pt, lo = doc_mid, mid, mid
            else:
                hi = mid
        if best_doc is None:
            best_doc, best_pt = _layout(lo), lo

    best_doc.write_pdf(str(OUTPUT_PDF))
    print(f"RENDERED OK: {OUTPUT_PDF} | pages={len(best_doc.pages)} | font_pt={best_pt:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
