"""Rich CLI for running the Drone Security Analyst Agent, demos, Q&A, and benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from drone_security.pipeline import DroneSecurityPipeline
from drone_security.simulator import (
    build_sample_mp4,
    generate_daily_patrol_scenario,
    generate_scalability_frames,
)
from drone_security.vlm_analyzer import create_analyzer, extract_video_frames_opencv

console = Console()


def _render_pipeline_results(
    result: object,
    pipeline: DroneSecurityPipeline,
    interactive: bool = False,
    include_sample_qa: bool = True,
) -> None:
    """Display frame logs, triggered alerts, summary, and optional Q&A in Rich tables."""
    log_table = Table(title="Indexed Frame Logs & Telemetry Fusion", show_lines=True)
    log_table.add_column("Frame", style="bold cyan", width=6)
    log_table.add_column("Time", style="magenta", width=6)
    log_table.add_column("Zone", style="green", width=18)
    log_table.add_column("Bat%", justify="right", width=5)
    log_table.add_column("Security Log Entry", style="white")
    for item in result.analyses:
        log_table.add_row(
            f"#{item.frame_id}",
            item.timestamp,
            item.location,
            f"{item.telemetry.battery_pct:.0f}%",
            item.log_entry,
        )
    console.print(log_table)

    alert_table = Table(title="Real-Time Security & Telemetry Alerts", show_lines=True)
    alert_table.add_column("ID", style="bold red", width=9)
    alert_table.add_column("Severity", style="bold yellow", width=9)
    alert_table.add_column("Rule", style="cyan", width=24)
    alert_table.add_column("Alert & Recommendation", style="white")
    for alert in result.alerts:
        alert_table.add_row(
            alert.alert_id,
            alert.severity.value,
            alert.rule_name,
            f"{alert.message}\n[dim]Recommendation: {alert.recommendation}[/dim]",
        )
    console.print(alert_table)

    console.print(
        Panel(
            f"[bold]{result.summary['one_sentence_summary']}[/bold]\n\n{result.summary['detailed_summary']}",
            title="Bonus: Video Patrol Summary",
            border_style="green",
        )
    )

    if include_sample_qa:
        sample_questions = [
            "Show all truck events",
            "How many times did the blue Ford F150 enter today?",
            "What objects were in the video?",
            "What happened at midnight?",
        ]
        qa_table = Table(title="Cross-Domain Frame Queries & Bonus Follow-Up Q&A", show_lines=True)
        qa_table.add_column("Query / Question", style="bold cyan", width=36)
        qa_table.add_column("Agent Response", style="white")
        for q in sample_questions:
            qa_table.add_row(q, pipeline.ask(q))
        console.print(qa_table)

    if interactive:
        console.print("[bold yellow]Interactive Q&A mode (type 'exit' to quit):[/bold yellow]")
        while True:
            user_q = input("\nAsk Drone Analyst > ").strip()
            if user_q.lower() in {"exit", "quit", "q"}:
                break
            if user_q:
                console.print(Panel(pipeline.ask(user_q), title="Agent Answer", border_style="blue"))


def run_demo(
    db_path: str = "artifacts/patrol_index.db",
    backend: str = "simulated",
    render_media: bool = True,
    interactive: bool = False,
) -> None:
    """Execute the full 24-hour simulated patrol demo and display logs, alerts, queries, and Q&A."""
    db_file = Path(db_path)
    if db_file.exists():
        db_file.unlink()

    frames = generate_daily_patrol_scenario(render_images=render_media, output_dir=Path("artifacts/frames"))
    if render_media:
        mp4_path = build_sample_mp4(frames, Path("artifacts/patrol_demo.mp4"))
        console.print(f"[cyan]Generated synthetic surveillance frames & MP4:[/cyan] {mp4_path}")

    pipeline = DroneSecurityPipeline(analyzer=create_analyzer(backend), db_path=db_file)
    try:
        result = pipeline.process_stream(frames)
        _render_pipeline_results(result, pipeline, interactive=interactive, include_sample_qa=True)
    finally:
        pipeline.close()


def run_benchmark(frame_count: int = 1000) -> None:
    """Benchmark frame-by-frame indexing and query latency across `frame_count` frames."""
    frames = generate_scalability_frames(frame_count)
    pipeline = DroneSecurityPipeline(db_path=":memory:")
    try:
        t0 = time.perf_counter()
        analyses = [pipeline.analyzer.analyze(f) for f in frames]
        for analysis in analyses:
            ctx = pipeline.context_manager.update(analysis)
            alerts = pipeline.alert_engine.evaluate(analysis, ctx)
            if alerts:
                pipeline.store.save_alerts(alerts)
        pipeline.store.index_frames(analyses)
        t_ingest = time.perf_counter() - t0

        t1 = time.perf_counter()
        truck_hits = pipeline.query_by_object("truck")
        t_obj = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        sem_hits = pipeline.search_semantic("blue Ford F150 main gate", limit=5)
        t_sem = (time.perf_counter() - t2) * 1000

        console.print(
            Panel(
                f"Indexed Frames: {frame_count}\n"
                f"Total Pipeline + SQLite/FTS5 Ingest Time: {t_ingest:.3f}s ({frame_count / t_ingest:.0f} frames/s)\n"
                f"Object Query ('truck') -> {len(truck_hits)} hits in {t_obj:.2f} ms\n"
                f"Semantic TF-IDF Query ('blue Ford F150 main gate') -> {len(sem_hits)} hits in {t_sem:.2f} ms",
                title="Scalability Benchmark",
                border_style="magenta",
            )
        )
    finally:
        pipeline.close()


def run_video(
    video_path: str,
    backend: str = "simulated",
    sample_every: int | None = None,
    max_frames: int = 30,
    zone: str = "Main Gate",
    start_hour: int = 12,
    interactive: bool = False,
) -> None:
    """Extract frames from an MP4 video with OpenCV and process them through the pipeline."""
    frames = extract_video_frames_opencv(
        Path(video_path),
        Path("artifacts/extracted_frames"),
        sample_every_n_frames=sample_every,
        default_zone=zone,
        start_hour=start_hour,
        max_frames=max_frames,
    )
    db_file = Path("artifacts/video_index.db")
    if db_file.exists():
        db_file.unlink()
    pipeline = DroneSecurityPipeline(analyzer=create_analyzer(backend), db_path=db_file)
    try:
        result = pipeline.process_stream(frames)
        _render_pipeline_results(result, pipeline, interactive=interactive, include_sample_qa=False)
    finally:
        pipeline.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Drone Security Analyst Agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run the full 24h simulated patrol demo")
    demo_p.add_argument("--backend", default="simulated", choices=["simulated", "blip", "clip"])
    demo_p.add_argument("--no-media", action="store_true", help="Skip generating PNG frames and MP4")
    demo_p.add_argument("--interactive", action="store_true", help="Enter interactive follow-up Q&A")

    bench_p = sub.add_parser("benchmark", help="Run indexing and query scalability benchmark")
    bench_p.add_argument("--frames", type=int, default=1000)

    vid_p = sub.add_parser("video", help="Process an MP4 video using OpenCV + VLM")
    vid_p.add_argument("path", help="Path to MP4 file")
    vid_p.add_argument("--backend", default="simulated", choices=["simulated", "blip", "clip"])
    vid_p.add_argument("--sample-every", type=int, default=None, help="Sample every N frames (default: ~1 frame/sec)")
    vid_p.add_argument("--max-frames", type=int, default=30, help="Maximum sampled frames to process")
    vid_p.add_argument("--zone", default="Main Gate", help="Telemetry zone name to attach")
    vid_p.add_argument("--start-hour", type=int, default=12, help="Starting patrol hour (0-23; e.g. 0 for midnight)")
    vid_p.add_argument("--interactive", action="store_true", help="Enter interactive follow-up Q&A after processing")

    args = parser.parse_args()
    if args.command == "demo":
        run_demo(backend=args.backend, render_media=not args.no_media, interactive=args.interactive)
    elif args.command == "benchmark":
        run_benchmark(frame_count=args.frames)
    elif args.command == "video":
        run_video(
            video_path=args.path,
            backend=args.backend,
            sample_every=args.sample_every,
            max_frames=args.max_frames,
            zone=args.zone,
            start_hour=args.start_hour,
            interactive=args.interactive,
        )


if __name__ == "__main__":
    main()
