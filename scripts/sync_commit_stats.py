#!/usr/bin/env python3
"""
Updates this repo's row in the Notion Projects tracker with commit momentum stats
(Last Commit, Commits This Week, Total Commits) — not a per-commit log, just an
at-a-glance "is this project still moving" signal for the Sunday review.

Same file works in any repo — it identifies its own row in Notion by matching
this repo's GitHub URL against the "Repo URL" property. Drop this into any
project (NEXUS-AI, treefe-voiceagent, Bhasha-Finetunning-Model, OmniMind, etc.)
alongside the matching workflow file, and it just works — no per-repo editing.

Requires one GitHub Actions secret:
  NOTION_TOKEN - Internal integration secret from notion.so/my-integrations
                 (the same one used for the DSA Log sync — just needs this
                 Projects database shared with it too, via Connections)

stdlib only, no pip install needed.
"""

import json
import os
import subprocess
import urllib.request
from datetime import datetime, timedelta, timezone

NOTION_TOKEN = os.environ["NOTION_TOKEN"]
PROJECTS_DATABASE_ID = os.environ.get("PROJECTS_DATABASE_ID", "8045f153698f4184950476d1a0fefd16")
NOTION_VERSION = "2022-06-28"
NOTION_API = "https://api.notion.com/v1"

REPO = os.environ["GITHUB_REPOSITORY"]  # e.g. "sumansatyaranjanpanda/NEXUS-AI", set automatically by Actions
REPO_URL = f"https://github.com/{REPO}"


def notion_request(method, path, body=None):
    req = urllib.request.Request(
        f"{NOTION_API}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={
            "Authorization": f"Bearer {NOTION_TOKEN}",
            "Notion-Version": NOTION_VERSION,
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode())


def find_project_page():
    result = notion_request(
        "POST",
        f"/databases/{PROJECTS_DATABASE_ID}/query",
        {"filter": {"property": "Repo URL", "url": {"equals": REPO_URL}}},
    )
    results = result.get("results", [])
    return results[0]["id"] if results else None


def get_commit_stats():
    all_dates = subprocess.run(
        ["git", "log", "--format=%ad", "--date=iso-strict"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()

    total = len(all_dates)
    if total == 0:
        return 0, 0, None

    last_commit = max(all_dates)  # ISO strings sort correctly
    week_ago = datetime.now(timezone.utc) - timedelta(days=7)
    this_week = sum(1 for d in all_dates if datetime.fromisoformat(d) >= week_ago)

    return total, this_week, last_commit[:10]  # date only, e.g. 2026-08-30


def main():
    page_id = find_project_page()
    if not page_id:
        print(f"No Projects row found with Repo URL = {REPO_URL}")
        print("Add this repo's URL to its Notion row's 'Repo URL' field, then this will start working.")
        return

    total, this_week, last_commit = get_commit_stats()
    if last_commit is None:
        print("No commits found — nothing to update.")
        return

    notion_request("PATCH", f"/pages/{page_id}", {
        "properties": {
            "Last Commit": {"date": {"start": last_commit}},
            "Commits This Week": {"number": this_week},
            "Total Commits": {"number": total},
        }
    })
    print(f"Updated {REPO}: {total} total commits, {this_week} this week, last on {last_commit}")


if __name__ == "__main__":
    main()
