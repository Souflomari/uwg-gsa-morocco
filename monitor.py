#!/usr/bin/env python3
"""Monitor batch progress and alert if stalled.

Usage:
    python monitor.py --watch                    # One-shot check
    python monitor.py --watch --loop --interval 300  # Continuous monitoring
    python monitor.py --setup-cron               # Print cron entry
    python monitor.py --status                   # Print progress summary
"""

import argparse
import json
import os
import smtplib
import sys
import time
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from pathlib import Path


PROJECT_ROOT = Path(__file__).parent
RESULTS_DIR = PROJECT_ROOT / "results"


def get_checkpoint_status():
    """Scan all checkpoint files and return status list."""
    statuses = []

    for phase in ["morris", "sobol"]:
        phase_dir = RESULTS_DIR / phase
        if not phase_dir.exists():
            continue

        for combo_dir in sorted(phase_dir.iterdir()):
            if not combo_dir.is_dir():
                continue

            ckpt_path = combo_dir / "checkpoint.json"
            results_csv = combo_dir / "results.csv"

            status = {
                "phase": phase,
                "combination": combo_dir.name,
                "checkpoint_exists": ckpt_path.exists(),
                "results_exists": results_csv.exists(),
            }

            if ckpt_path.exists():
                with open(ckpt_path) as f:
                    ckpt = json.load(f)
                status["total"] = ckpt.get("total_runs", 0)
                status["completed"] = len(ckpt.get("completed_indices", []))
                status["errors"] = len(ckpt.get("error_indices", []))
                status["last_updated"] = ckpt.get("last_updated")
                status["started_at"] = ckpt.get("started_at")

                if status["total"] > 0:
                    done = status["completed"] + status["errors"]
                    status["progress_pct"] = round(done / status["total"] * 100, 1)
                    status["is_complete"] = done >= status["total"]
                else:
                    status["progress_pct"] = 0
                    status["is_complete"] = False

                # Check staleness
                if status["last_updated"] and not status["is_complete"]:
                    last = datetime.fromisoformat(status["last_updated"])
                    age_hours = (datetime.now() - last).total_seconds() / 3600
                    status["stale_hours"] = round(age_hours, 1)
                else:
                    status["stale_hours"] = 0
            else:
                status["total"] = 0
                status["completed"] = 0
                status["errors"] = 0
                status["progress_pct"] = 0
                status["is_complete"] = False
                status["stale_hours"] = 0

            statuses.append(status)

    return statuses


def print_status():
    """Print a summary table of all batch progress."""
    statuses = get_checkpoint_status()

    if not statuses:
        print("No batch results found.")
        return

    print(f"\n{'Phase':<8} {'Combination':<45} {'Progress':>10} "
          f"{'Errors':>7} {'Stale(h)':>9} {'Status':<10}")
    print("-" * 95)

    for s in statuses:
        if s["total"] > 0:
            prog = f"{s['completed']}/{s['total']}"
        else:
            prog = "N/A"

        if s["is_complete"]:
            status_str = "DONE"
        elif s["stale_hours"] > 6:
            status_str = "STALLED!"
        elif s["completed"] > 0:
            status_str = "RUNNING"
        else:
            status_str = "PENDING"

        print(f"{s['phase']:<8} {s['combination']:<45} {prog:>10} "
              f"{s['errors']:>7} {s['stale_hours']:>9.1f} {status_str:<10}")

    # Summary
    total_runs = sum(s["total"] for s in statuses)
    total_done = sum(s["completed"] for s in statuses)
    total_err = sum(s["errors"] for s in statuses)
    n_stalled = sum(1 for s in statuses if s["stale_hours"] > 6
                    and not s["is_complete"])

    print(f"\nOverall: {total_done}/{total_runs} completed, "
          f"{total_err} errors, {n_stalled} stalled combinations")


def check_and_alert(stall_hours=6):
    """Check for stalled batches and send email alert if found."""
    statuses = get_checkpoint_status()
    stalled = [s for s in statuses
               if s["stale_hours"] > stall_hours and not s["is_complete"]]

    if not stalled:
        print(f"[{datetime.now().isoformat()}] All batches healthy.")
        return False

    msg_lines = [
        f"UWG GSA Pipeline — STALL ALERT",
        f"Timestamp: {datetime.now().isoformat()}",
        f"Stall threshold: {stall_hours} hours",
        f"",
        f"Stalled combinations ({len(stalled)}):",
    ]
    for s in stalled:
        msg_lines.append(
            f"  - {s['phase']}/{s['combination']}: "
            f"{s['completed']}/{s['total']} done, "
            f"stale {s['stale_hours']:.1f}h"
        )

    alert_text = "\n".join(msg_lines)
    print(alert_text)

    # Try to send email
    smtp_host = os.environ.get("SMTP_HOST")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ.get("SMTP_USER", "")
    smtp_pass = os.environ.get("SMTP_PASS", "")
    alert_email = os.environ.get("ALERT_EMAIL")

    if smtp_host and alert_email:
        try:
            msg = MIMEText(alert_text)
            msg["Subject"] = f"[UWG-GSA] STALL: {len(stalled)} combinations"
            msg["From"] = smtp_user or "uwg-gsa@monitor"
            msg["To"] = alert_email

            with smtplib.SMTP(smtp_host, smtp_port) as server:
                if smtp_port == 587:
                    server.starttls()
                if smtp_user and smtp_pass:
                    server.login(smtp_user, smtp_pass)
                server.send_message(msg)
            print(f"Alert email sent to {alert_email}")
        except Exception as e:
            print(f"Email send failed: {e}")
    else:
        print("(Email not configured — set SMTP_HOST and ALERT_EMAIL env vars)")

    # Log to file
    log_path = RESULTS_DIR / "monitor.log"
    with open(log_path, "a") as f:
        f.write(f"\n{alert_text}\n{'='*60}\n")

    return True


def main():
    parser = argparse.ArgumentParser(
        description="UWG GSA Pipeline Monitor"
    )
    parser.add_argument("--status", action="store_true",
                        help="Print progress summary")
    parser.add_argument("--watch", action="store_true",
                        help="Check for stalled batches")
    parser.add_argument("--loop", action="store_true",
                        help="Continuous monitoring (use with --watch)")
    parser.add_argument("--interval", type=int, default=300,
                        help="Loop interval in seconds (default: 300)")
    parser.add_argument("--stall-hours", type=float, default=6,
                        help="Hours before declaring stall (default: 6)")
    parser.add_argument("--setup-cron", action="store_true",
                        help="Print crontab entry for scheduled monitoring")

    args = parser.parse_args()

    if args.setup_cron:
        script = Path(__file__).resolve()
        python = sys.executable
        print(f"# Add to crontab (crontab -e):")
        print(f"# Runs every 30 minutes")
        print(f"*/30 * * * * cd {PROJECT_ROOT} && {python} {script} --watch "
              f">> {RESULTS_DIR}/monitor.log 2>&1")
        return

    if args.status:
        print_status()
        return

    if args.watch:
        if args.loop:
            print(f"Continuous monitoring (interval={args.interval}s, "
                  f"stall={args.stall_hours}h)")
            print("Press Ctrl+C to stop.\n")
            while True:
                check_and_alert(stall_hours=args.stall_hours)
                time.sleep(args.interval)
        else:
            check_and_alert(stall_hours=args.stall_hours)
        return

    # Default: show status
    print_status()


if __name__ == "__main__":
    main()
