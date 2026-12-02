"""Generate the comprehensive PDF evaluation report using ReportLab and live pipeline results."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from drone_security.pipeline import DroneSecurityPipeline
from drone_security.simulator import generate_daily_patrol_scenario, generate_scalability_frames


def _collect_live_metrics() -> dict[str, object]:
    """Run the actual pipeline and benchmark to embed verified results in the PDF."""
    frames = generate_daily_patrol_scenario(render_images=False)
    pipeline = DroneSecurityPipeline(db_path=":memory:")
    try:
        result = pipeline.process_stream(frames)
        qa_pairs = [
            ("What objects were in the video?", pipeline.ask("What objects were in the video?")),
            ("Show all truck events", pipeline.ask("Show all truck events")),
            (
                "How many times did the blue Ford F150 enter today?",
                pipeline.ask("How many times did the blue Ford F150 enter today?"),
            ),
            ("What happened at midnight?", pipeline.ask("What happened at midnight?")),
        ]
    finally:
        pipeline.close()

    bench_frames = generate_scalability_frames(1000)
    bench_pipe = DroneSecurityPipeline(db_path=":memory:")
    try:
        t0 = time.perf_counter()
        analyses = [bench_pipe.analyzer.analyze(f) for f in bench_frames]
        bench_pipe.store.index_frames(analyses)
        ingest_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        truck_hits = bench_pipe.query_by_object("truck")
        obj_ms = (time.perf_counter() - t1) * 1000
        t2 = time.perf_counter()
        sem_hits = bench_pipe.search_semantic("blue Ford F150 main gate", limit=5)
        sem_ms = (time.perf_counter() - t2) * 1000
    finally:
        bench_pipe.close()

    return {
        "analyses": result.analyses,
        "alerts": result.alerts,
        "summary": result.summary,
        "qa_pairs": qa_pairs,
        "bench": {
            "frames": 1000,
            "ingest_s": ingest_s,
            "truck_hits": len(truck_hits),
            "obj_ms": obj_ms,
            "sem_hits": len(sem_hits),
            "sem_ms": sem_ms,
        },
    }


def build_pdf(output_path: Path, video_url: str | None = None) -> Path:
    """Create the assignment PDF report at `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = _collect_live_metrics()

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, spaceAfter=8, textColor=colors.HexColor("#123456"))
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1E4E79"))
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13, spaceAfter=6)
    mono = ParagraphStyle("Mono", parent=styles["Code"], fontSize=8.5, leading=11, backColor=colors.HexColor("#F4F6F8"))

    story = []
    story.append(Paragraph("Drone Security Analyst Agent — Engineering Report", h1))
    story.append(
        Paragraph(
            "Prototype Design, VLM Trade-Offs, Cross-Domain Frame Indexing, QA Validation, and AI-Assisted Development Summary",
            body,
        )
    )
    story.append(Spacer(1, 6))

    # 1. Problem & Feature Spec
    story.append(Paragraph("1. Feature Specification & Property Value", h2))
    story.append(
        Paragraph(
            "Fixed properties monitored by docked autonomous drones generate continuous telemetry and video feeds that "
            "human operators cannot monitor 24/7. This prototype delivers: (1) synchronized telemetry and visual frame "
            "fusion, (2) context-aware real-time alerting for midnight loitering, repeat vehicle entries, restricted "
            "zones, and low battery, and (3) a searchable frame-by-frame index with conversational Q&A and 1-sentence "
            "video summarization.",
            body,
        )
    )

    # 2. Assumptions & Tool Choices
    story.append(Paragraph("2. Assumptions & Tooling Justifications", h2))
    story.append(
        Paragraph(
            "<b>BLIP vs. CLIP vs. Simulated VLM:</b> CLIP (<i>openai/clip-vit-base-patch32</i>) provides fast zero-shot "
            "classification against known security labels, while BLIP (<i>Salesforce/blip-image-captioning-base</i>) "
            "generates open-ended natural-language captions for novel scenes. To guarantee deterministic execution on "
            "CPU-only environments and offline CI, the pipeline abstracts all backends behind a unified "
            "<i>FrameAnalyzer</i> interface with a deterministic <i>SimulatedVLMAnalyzer</i> alongside real BLIP, CLIP, "
            "and OpenCV MP4 adapters.",
            body,
        )
    )
    story.append(
        Paragraph(
            "<b>Cross-Domain Indexing (SQLite + FTS5 + TF-IDF):</b> Rather than requiring an external vector database "
            "server, each frame is stored in normalized SQLite tables (<i>frames</i>, <i>frame_objects</i>, <i>alerts</i>) "
            "paired with an FTS5 BM25 virtual table and in-process TF-IDF cosine ranking. This supports exact temporal "
            "filtering, object attribute queries, and natural-language search in milliseconds.",
            body,
        )
    )
    story.append(
        Paragraph(
            "<b>LangChain Agent Design:</b> Six LangChain <i>@tool</i> functions wrap the index and entity ledger. "
            "When an API key (OpenAI/Gemini) is configured, the LLM invokes tools dynamically; when offline, a "
            "deterministic local tool router executes the exact same tools with zero hallucinations.",
            body,
        )
    )

    # 3. Observed Results
    story.append(Paragraph("3. Observed Prototype Outputs (24-Hour Patrol Scenario)", h2))
    story.append(Paragraph(f"<b>Bonus 1-Sentence Summary:</b> {data['summary']['one_sentence_summary']}", body))

    log_rows = [["Frame", "Time", "Zone", "Log Output"]]
    for item in data["analyses"]:
        log_rows.append([f"#{item.frame_id}", item.timestamp, item.location, item.log_entry])
    log_tbl = Table(log_rows, colWidths=[0.6 * inch, 0.65 * inch, 1.45 * inch, 4.3 * inch])
    log_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123456")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(log_tbl)
    story.append(Spacer(1, 8))

    alert_rows = [["Alert ID", "Severity", "Rule", "Message"]]
    for al in data["alerts"]:
        alert_rows.append([al.alert_id, al.severity.value, al.rule_name, al.message])
    alert_tbl = Table(alert_rows, colWidths=[0.8 * inch, 0.8 * inch, 1.75 * inch, 3.65 * inch])
    alert_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#8B1E1E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(alert_tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("4. Follow-Up Q&A & Scalability Benchmark", h2))
    for q, ans in data["qa_pairs"]:
        story.append(Paragraph(f"<b>Q:</b> {q}<br/><b>A:</b> {ans.replace(chr(10), '<br/>')}", mono))
        story.append(Spacer(1, 4))

    bench = data["bench"]
    story.append(
        Paragraph(
            f"<b>Scalability Benchmark ({bench['frames']} frames):</b> Pipeline analysis + SQLite/FTS5 indexing "
            f"completed in <b>{bench['ingest_s']:.3f}s</b>; object query ('truck') returned {bench['truck_hits']} "
            f"matches in <b>{bench['obj_ms']:.2f} ms</b>; semantic TF-IDF query returned {bench['sem_hits']} matches "
            f"in <b>{bench['sem_ms']:.2f} ms</b>.",
            body,
        )
    )

    # 5. AI Tool Usage & Future Improvements
    story.append(Paragraph("5. AI-Assisted Workflow & Future Roadmap", h2))
    story.append(
        Paragraph(
            "<b>How AI Tools Accelerated Development:</b> AI coding assistance (Antigravity) generated initial Pydantic "
            "data models, SQLite FTS5 schema boilerplate, LangChain tool definitions, and unit test scaffolding. "
            "Architecture decisions, curfew/loitering thresholds, repeat-vehicle entity normalization, and offline "
            "fallback guarantees were reviewed, refined, and validated via automated pytest runs.",
            body,
        )
    )
    story.append(
        Paragraph(
            "<b>Future Enhancements (With Additional Time):</b> (1) GPU-accelerated Qwen2-VL or LLaVA-NeXT inference "
            "for license-plate OCR, (2) dense CLIP embedding storage in FAISS/ChromaDB for visual image-to-text search, "
            "and (3) live RTSP drone video ingestion with WebSocket alert streaming to a SOC dashboard.",
            body,
        )
    )

    # 6. Demo Video References
    story.append(Paragraph("6. Demo Video References", h2))
    video_ref = video_url.strip() if video_url and video_url.strip() else "[Insert Google Drive Voiceover Demo Video Link Here]"
    story.append(
        Paragraph(
            f"<b>Voiceover Walkthrough Video:</b> {video_ref}<br/>"
            "<b>Demo Walkthrough Coverage:</b> (1) System architecture &amp; feature spec overview, (2) live 24-hour "
            "simulated patrol execution with generated synthetic surveillance video (<i>artifacts/patrol_demo.mp4</i>) "
            "and real-time alerts, (3) bonus 1-sentence video summary and interactive follow-up Q&amp;A, and (4) "
            "1,000-frame scalability benchmark and automated pytest verification.",
            body,
        )
    )

    doc.build(story)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the Drone Security Analyst PDF report.")
    parser.add_argument("--video-url", default=None, help="Google Drive or hosted URL of the voiceover demo video.")
    args = parser.parse_args()
    out = build_pdf(Path("docs/Drone_Security_Analyst_Report.pdf"), video_url=args.video_url)
    print(f"Generated PDF report: {out}")
