#!/usr/bin/env python3
"""SessionEnd/Stop hook: archive this session's transcript into the project.

Claude Code already keeps the canonical transcript under
~/.claude/projects/<project>/<session_id>.jsonl. This hook copies it into the
repo workspace (playground/session_logs/, which is gitignored) so the raw
conversation log lives next to the code and survives independent of the global
~/.claude store.

Registered on both SessionEnd and Stop: a clean exit triggers SessionEnd, but
a dropped connection or killed terminal never does, so Stop (fires after every
assistant turn) is the backstop that keeps the on-disk copy at most one turn
stale. Each session_id reuses and overwrites a single file across all calls so
a chatty session doesn't leave hundreds of near-duplicate files; different
sessions never share a file. It never blocks: any failure exits 0.
"""

import datetime
import json
import shutil
import sys
from pathlib import Path

DEST_DIR = Path("/data/starVLA/playground/session_logs")


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return 0

    transcript_path = payload.get("transcript_path")
    session_id = payload.get("session_id") or "unknown"
    if not transcript_path:
        return 0

    src = Path(transcript_path)
    if not src.is_file():
        return 0

    try:
        DEST_DIR.mkdir(parents=True, exist_ok=True)
        existing = sorted(DEST_DIR.glob(f"*_{session_id}.jsonl"))
        if existing:
            dest = existing[-1]
        else:
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            dest = DEST_DIR / f"{stamp}_{session_id}.jsonl"
        shutil.copy2(src, dest)
    except Exception:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
