from pathlib import Path

import os
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Verifiable_AI_Blockchain_Assisted_Platform_for_Adversarial_AI_Attacks.docx"
FIG = ROOT / "architecture_flow.png"

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
NAVY = "0B2545"
GRAY = "555555"
LIGHT_BLUE = "E8EEF5"
LIGHT_GRAY = "F2F4F7"
CAUTION = "FFF4D6"


def shade(cell, color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), color)
    tc_pr.append(shd)


def cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_cell_width(cell, dxa):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(dxa))
    tc_w.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths):
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    tbl_w.set(qn("w:w"), str(sum(widths)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = OxmlElement("w:tblInd")
    tbl_ind.set(qn("w:w"), "120")
    tbl_ind.set(qn("w:type"), "dxa")
    tbl_pr.append(tbl_ind)
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            set_cell_width(cell, width)
            cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_font(run, size=11, color="000000", bold=False, italic=False):
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    run.bold = bold
    run.italic = italic


def add_text(doc, text, style="Normal", bold_prefix=None):
    p = doc.add_paragraph(style=style)
    if bold_prefix and text.startswith(bold_prefix):
        run = p.add_run(bold_prefix)
        set_font(run, bold=True)
        run = p.add_run(text[len(bold_prefix):])
        set_font(run)
    else:
        run = p.add_run(text)
        set_font(run)
    return p


def add_bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.208
    set_font(p.add_run(text))


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    set_font(p.add_run(text), size={1: 16, 2: 13, 3: 12}[level], color={1: BLUE, 2: BLUE, 3: DARK_BLUE}[level], bold=True)
    return p


def make_architecture_figure():
    fig, ax = plt.subplots(figsize=(7.3, 3.4), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    boxes = [
        (0.35, 3.25, "Client local\ntraining", "#E8EEF5"),
        (2.2, 3.25, "Hybrid risk +\ntrust score", "#E8EEF5"),
        (4.05, 3.25, "RAVS selects\nverification budget", "#DCEAF7"),
        (5.9, 3.25, "Proof-policy\nverification", "#FFF4D6"),
        (7.75, 3.25, "Accept or reject\nbefore FedAvg", "#E8EEF5"),
    ]
    for x, y, label, color in boxes:
        patch = FancyBboxPatch((x, y), 1.45, 0.85, boxstyle="round,pad=0.07", fc=color, ec="#2E74B5", lw=1.1)
        ax.add_patch(patch)
        ax.text(x + 0.725, y + 0.425, label, ha="center", va="center", fontsize=8.2, color="#0B2545", weight="bold")
    for x in [1.8, 3.65, 5.5, 7.35]:
        ax.annotate("", (x + 0.34, 3.67), (x, 3.67), arrowprops=dict(arrowstyle="->", color="#2E74B5", lw=1.3))
    patch = FancyBboxPatch((2.3, 1.05), 5.55, 0.85, boxstyle="round,pad=0.08", fc="#F2F4F7", ec="#1F4D78", lw=1.1)
    ax.add_patch(patch)
    ax.text(5.075, 1.47, "Merkle update commitment + hash-chained audit ledger + verifier traceability", ha="center", va="center", fontsize=8.7, color="#0B2545", weight="bold")
    ax.annotate("", (5.08, 1.93), (5.08, 3.12), arrowprops=dict(arrowstyle="->", color="#1F4D78", lw=1.2))
    fig.tight_layout(pad=0.25)
    fig.savefig(FIG, bbox_inches="tight")
    plt.close(fig)


def build():
    make_architecture_figure()
    doc = Document()
    section = doc.sections[0]
    section.top_margin = section.bottom_margin = Inches(1)
    section.left_margin = section.right_margin = Inches(1)
    section.header_distance = section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.333
    for level, before, after, size, color in [(1, 18, 10, 16, BLUE), (2, 12, 6, 13, BLUE), (3, 8, 4, 12, DARK_BLUE)]:
        style = styles[f"Heading {level}"]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_font(header.add_run("Verifiable AI | Teacher Project Brief"), size=9, color=GRAY)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(footer.add_run("Research prototype - pilot evidence only"), size=9, color=GRAY)

    # Cover
    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("PROJECT REPORT"), size=11, color=BLUE, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("Verifiable AI: A Blockchain-Assisted Platform for Adversarial AI Attacks"), size=25, color=NAVY, bold=True)
    p.paragraph_format.space_after = Pt(10)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("Simple explanation of the system, its novelty algorithm, architecture, results, and research plan"), size=14, color=GRAY)
    p.paragraph_format.space_after = Pt(30)
    callout = doc.add_table(rows=1, cols=1)
    set_table_geometry(callout, [9360])
    shade(callout.cell(0, 0), LIGHT_BLUE)
    p = callout.cell(0, 0).paragraphs[0]
    set_font(p.add_run("Main idea: Instead of verifying every federated-learning update, our Risk-Aware Verification Scheduler (RAVS) uses a limited budget to check the updates that look most risky."), size=12, color=NAVY, bold=True)
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("Prepared for teacher review | Current status: working research prototype with preliminary MNIST pilot results"), size=10, color=GRAY, italic=True)
    doc.add_page_break()

    add_heading(doc, "1. Project in one minute")
    add_text(doc, "This project studies how to make federated learning safer when some client devices may send harmful model updates. In federated learning, many devices train a shared AI model without sending their raw data to the server. This protects privacy, but it also creates a security problem: a malicious device may send a poisoned update that changes the global model.")
    add_text(doc, "Checking every client update is safer but expensive. Our project asks whether a system can intelligently choose only a small number of risky updates to verify, while keeping security close to full verification.")
    add_heading(doc, "What is the research paper about?", 2)
    add_text(doc, "The paper is about risk-aware scheduling of verification in non-IID federated learning. The proposed scheduler decides which client updates should receive expensive checking. Blockchain-style logging, Merkle commitments, and the proof interface support the platform, but they are not presented as the novelty by themselves.")
    add_heading(doc, "2. Novel contribution: RAVS", 1)
    add_text(doc, "RAVS stands for Risk-Aware Verification Scheduling. It gives every submitted update a risk score and spends the verification budget on updates with the greatest risk. Risk comes from the current update behaviour, the client trust history, and earlier verification failures.")
    add_heading(doc, "How RAVS makes its decision", 2)
    add_bullet(doc, "The detector calculates a hybrid risk score from spectral anomaly, Mahalanobis deviation, cosine deviation, and trust.")
    add_bullet(doc, "RAVS adds the client’s previous verification-failure history to this risk.")
    add_bullet(doc, "The scheduler converts risk into a probability and selects a fixed number of clients without replacement.")
    add_bullet(doc, "If a selected update fails verification, it is rejected before FedAvg aggregation.")
    add_text(doc, "In simple words: RAVS tries to spend expensive checks where they are most likely to stop an attack.", bold_prefix="In simple words: ")
    add_heading(doc, "Mathematical description", 2)
    add_text(doc, "Hybrid risk: RiskScore(i) = a x Spectral(i) + b x Mahalanobis(i) + c x CosineDeviation(i) + d x (1 - Trust(i)).")
    add_text(doc, "RAVS scheduling score: q(i) = RiskScore(i) + lambda x historical verification-failure rate(i).")
    add_text(doc, "Selection probability: P(i) = exp(q(i)/tau) / sum of exp(q(j)/tau) across participating clients.")
    add_text(doc, "The uniform-sampling comparison uses P(detect) = 1 - C(N-F,k) / C(N,k), where N is the number of clients, F is the number of attackers, and k is the verification budget.")

    add_heading(doc, "3. Complete system architecture", 1)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(FIG), width=Inches(6.25))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(cap.add_run("Figure 1. End-to-end Verifiable AI platform architecture."), size=9, color=GRAY, italic=True)
    add_heading(doc, "What each layer does", 2)
    layers = [
        ("Federated learning", "Clients train locally; the server aggregates only accepted updates."),
        ("Risk and detection", "Calculates a hybrid risk score and updates client trust."),
        ("RAVS scheduler", "Chooses which updates to verify under a limited budget."),
        ("Verification policy", "Checks the benchmark proof statement and rejects invalid selected updates before aggregation."),
        ("Integrity", "Hashes updates and produces a Merkle root for each round."),
        ("Audit ledger", "Stores a hash-chained, append-only record of each decision."),
        ("Traceability", "Maps high-level verifier rules to the code that enforces them."),
    ]
    table = doc.add_table(rows=1, cols=2)
    set_table_geometry(table, [2700, 6660])
    for cell, text in zip(table.rows[0].cells, ["Layer", "Purpose in simple language"]):
        shade(cell, LIGHT_BLUE); set_font(cell.paragraphs[0].add_run(text), bold=True, color=NAVY)
    for a, b in layers:
        cells = table.add_row().cells
        set_font(cells[0].paragraphs[0].add_run(a), bold=True, color=DARK_BLUE)
        set_font(cells[1].paragraphs[0].add_run(b))

    add_heading(doc, "4. What does “verified data checking” mean here?", 1)
    add_text(doc, "The system does not upload or read a client’s raw training data. It checks the submitted model update against a declared policy. For a selected update, the policy says that the update should be linked to the committed global model, use declared training settings, and remain within an allowed update-norm bound.")
    warn = doc.add_table(rows=1, cols=1)
    set_table_geometry(warn, [9360])
    shade(warn.cell(0, 0), CAUTION)
    set_font(warn.cell(0, 0).paragraphs[0].add_run("Important honesty statement: the current proof verifier is a benchmark prototype. Its training-procedure attestation is controlled experiment ground truth, not cryptographic zero-knowledge proof. Therefore, the project should not yet claim cryptographic security."), color="7A5A00", bold=True)

    add_heading(doc, "5. Comparison with current approaches", 1)
    comparison = doc.add_table(rows=1, cols=3)
    set_table_geometry(comparison, [2100, 3600, 3660])
    for cell, text in zip(comparison.rows[0].cells, ["Approach", "What it does", "Main limitation"]):
        shade(cell, LIGHT_GRAY); set_font(cell.paragraphs[0].add_run(text), bold=True, color=NAVY)
    rows = [
        ("FedAvg", "Aggregates all client updates.", "No verification or auditability for harmful updates."),
        ("Krum", "Uses robust aggregation to reduce influence of outliers.", "Does not provide proof checking, Merkle integrity, or audit scheduling."),
        ("Detector only", "Flags unusual updates based on statistics.", "Can have false positives under non-IID client data."),
        ("Uniform PoS", "Randomly verifies a fixed number of updates.", "May spend verification effort on low-risk clients."),
        ("Full verification", "Verifies every update.", "Strong baseline but highest verification cost."),
        ("RAVS (ours)", "Uses risk, trust, and verification history to prioritize checking.", "Current verifier is simulated and needs larger experiments."),
    ]
    for row in rows:
        cells = comparison.add_row().cells
        for c, text in zip(cells, row): set_font(c.paragraphs[0].add_run(text))

    add_heading(doc, "6. Current measured pilot results", 1)
    add_text(doc, "We completed a three-seed MNIST pilot with five non-IID clients, one model-replacement attacker, Dirichlet alpha = 0.5, and a 60% verification budget for PoS variants. These are preliminary results, not final paper evidence.")
    results = doc.add_table(rows=1, cols=4)
    set_table_geometry(results, [3100, 2050, 2050, 2160])
    for cell, text in zip(results.rows[0].cells, ["Method", "ASR (lower is better)", "Verification rate", "Interpretation"]):
        shade(cell, LIGHT_BLUE); set_font(cell.paragraphs[0].add_run(text), bold=True, color=NAVY)
    data = [
        ("FedAvg", "0.7399 +/- 0.4505", "0%", "No update verification"),
        ("Uniform PoS", "0.6667 +/- 0.5774", "60%", "Random verification"),
        ("RAVS", "0.1175 +/- 0.0997", "60%", "Risk-aware verification pilot"),
        ("Full verification", "0.0442 +/- 0.0597", "100%", "Security-cost reference"),
        ("Krum", "0.0442 +/- 0.0597", "0%", "Robust aggregation reference"),
    ]
    for row in data:
        cells = results.add_row().cells
        for c, text in zip(cells, row): set_font(c.paragraphs[0].add_run(text))
    add_text(doc, "Pilot interpretation: RAVS had lower attack success than FedAvg and uniform sampling while verifying only 60% of updates. Full verification and Krum had the lowest pilot ASR. In this short pilot, detector TPR was zero; the observed RAVS protection came from sampled verification and rejection, not from detector-only blocking.")

    add_heading(doc, "7. Evidence that the architecture is actually enforced", 1)
    add_bullet(doc, "A sampled update with an invalid proof result is excluded before FedAvg aggregation.")
    add_bullet(doc, "In a two-round MNIST RAVS validation, the malicious update was sampled and rejected in both rounds.")
    add_bullet(doc, "The validation ledger passed hash-chain integrity checking.")
    add_bullet(doc, "The two new rounds generated ten Merkle-annotated audit entries and two different round roots.")
    add_text(doc, "This validates the system pipeline. It does not yet prove that the method is cryptographically secure or universally superior.")

    add_heading(doc, "8. What is complete and what remains before publication", 1)
    complete = doc.add_table(rows=1, cols=2)
    set_table_geometry(complete, [4680, 4680])
    for cell, text, color in zip(complete.rows[0].cells, ["Completed prototype work", "Required work before paper submission"], [LIGHT_BLUE, CAUTION]):
        shade(cell, color); set_font(cell.paragraphs[0].add_run(text), bold=True, color=NAVY)
    left = ["RAVS design and implementation", "Proof-policy aggregation gate", "Merkle commitment tracking", "Hash-chained audit ledger", "Verifier traceability table", "Three-seed MNIST pilot"]
    right = ["At least 3-5 seeds with 20+ rounds", "Full MNIST training data", "Attack, alpha, malicious-fraction, and budget sweeps", "Confidence intervals and statistical analysis", "Real prover backend or strictly prototype-scoped claim", "CIFAR-10 evaluation if resources permit"]
    row = complete.add_row().cells
    for target, items in zip(row, [left, right]):
        for item in items:
            p = target.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(3)
            set_font(p.add_run(item), size=10.5)

    add_heading(doc, "9. Recommended teacher discussion points", 1)
    add_bullet(doc, "The problem: full verification is too expensive, but no verification is unsafe.")
    add_bullet(doc, "The novelty: RAVS chooses high-risk updates for checking with a limited budget.")
    add_bullet(doc, "The architecture: verification controls aggregation, while Merkle commitments and audit logs make decisions traceable.")
    add_bullet(doc, "The evidence: a multi-seed MNIST pilot and an end-to-end enforcement validation already run successfully.")
    add_bullet(doc, "The honest limitation: the verifier is currently simulated; a larger study and real prover integration are needed for a final research-paper claim.")

    add_heading(doc, "10. Conclusion", 1)
    add_text(doc, "Verifiable AI is a working research prototype for adversarial federated learning. Its key algorithm, RAVS, prioritizes verification based on risk and history instead of verifying all updates. The platform combines this scheduler with proof-policy rejection, integrity commitments, audit logging, and traceability. The present results are promising pilot evidence and provide a strong base for a final experimental study.")

    add_heading(doc, "References", 1)
    refs = [
        "McMahan, B. et al. Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS, 2017.",
        "Bagdasaryan, E. et al. How To Backdoor Federated Learning. AISTATS, 2020.",
        "Blanchard, P. et al. Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent. NeurIPS, 2017.",
        "Merkle, R. A Digital Signature Based on a Conventional Encryption Function. CRYPTO, 1987.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        set_font(p.add_run(ref), size=10)

    doc.core_properties.title = "Verifiable AI: A Blockchain-Assisted Platform for Adversarial AI Attacks"
    doc.core_properties.subject = "Teacher project report"
    doc.core_properties.author = ""
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
