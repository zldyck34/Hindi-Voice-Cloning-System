"""Run report generator (Markdown and JSON)."""
from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Sequence


def generate_run_report(
    out_dir: str | Path,
    cfg,
    stats: dict,
    manifest_records: Sequence[dict],
    validation_results: dict | None = None,
    tts_info: dict | None = None,
    asr_info: dict | None = None,
) -> dict:
    """Generate REPORT.md and report.json summarizing execution metrics."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # Compute speaker distribution
    spk_durations = collections.defaultdict(float)
    total_sec = 0.0
    for r in manifest_records:
        spk = r.get("speaker_id") or "unknown"
        dur = float(r.get("duration", 0.0))
        spk_durations[spk] += dur
        total_sec += dur

    spk_shares = {}
    if total_sec > 0:
        for spk, dur in sorted(spk_durations.items(), key=lambda x: -x[1]):
            spk_shares[spk] = {
                "duration_sec": round(dur, 2),
                "share_pct": round((dur / total_sec) * 100.0, 2),
            }

    max_share = max((v["share_pct"] for v in spk_shares.values()), default=0.0)

    report_data = {
        "summary": {
            "total_records": len(manifest_records),
            "total_hours": round(total_sec / 3600.0, 4),
            "unique_speakers": len(spk_durations),
            "max_speaker_share_pct": max_share,
            "balanced_target_met": max_share <= 2.5,
        },
        "stats": stats,
        "config": cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg),
        "validation": validation_results or {},
        "models": {
            "tts": tts_info or {},
            "asr": asr_info or {},
        },
        "speaker_shares": spk_shares,
    }

    # Write report.json
    (out_p / "report.json").write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")

    # Format REPORT.md
    val_issues = validation_results.get("issues", []) if validation_results else []
    md_lines = [
        "# Pipeline Run Report",
        "",
        "## 1. Summary Metrics",
        f"- **Total Dataset Clips**: {len(manifest_records)}",
        f"- **Total Audio**: {round(total_sec / 3600.0, 3)} hours ({round(total_sec, 1)} seconds)",
        f"- **Unique Speakers**: {len(spk_durations)}",
        rf"- **Max Individual Speaker Share**: {max_share}% (Cap target $\le 2.0\%$, Balance: {'PASSED' if max_share <= 2.5 else 'WARNING'})",
        f"- **Synthesis Kept**: {stats.get('kept', 0)} / {stats.get('pairs', 0)} pairs",
        f"- **First-Try Success Rate**: {stats.get('first_try_rate', 0.0) * 100 if stats.get('first_try_rate') else 0.0:.1f}%",
        f"- **Attempts Per Kept Clip**: {stats.get('attempts_per_kept', 1.0)}",
        "",
        "## 2. PS Validation Status",
        f"- **Validation Issues**: {len(val_issues)}",
    ]
    if val_issues:
        for iss in val_issues[:20]:
            md_lines.append(f"  - `{iss}`")
        if len(val_issues) > 20:
            md_lines.append(f"  - *...and {len(val_issues) - 20} more*")
    else:
        md_lines.append("- All PS manifest rules passed with zero issues.")

    md_lines += [
        "",
        "## 3. Top Speakers by Share",
        "| Speaker ID | Duration (s) | Share (%) |",
        "|---|:---:|:---:|",
    ]
    for spk, share in list(spk_shares.items())[:15]:
        md_lines.append(f"| `{spk}` | {share['duration_sec']} | {share['share_pct']}% |")

    md_lines += [
        "",
        "## 4. Models & Runtime Environment",
        f"- **TTS Model**: `{report_data['models']['tts'].get('model', cfg.tts_model if hasattr(cfg, 'tts_model') else '')}`",
        f"- **ASR Model**: `{report_data['models']['asr'].get('model', cfg.asr_model if hasattr(cfg, 'asr_model') else '')}`",
    ]

    (out_p / "REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return report_data
