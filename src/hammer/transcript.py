"""Editable transcript.json store and conversion to Copilot SDK history events."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_ARCHIVE_NAME_RE = re.compile(r"^transcript-(edit|rejected)-(\d+)\.json$")


IMAGE_PART_DOC = '{"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}}'


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json_atomic(path: Path, data: Any) -> bytes:
    raw = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return raw


@dataclass
class EditCheck:
    edited: bool
    valid: bool
    items_before: int
    items_after: int
    tail_kept: int = 0
    error: str = ""
    archive_path: Path | None = None


class TranscriptError(ValueError):
    """Raised when a transcript cannot be converted to valid SDK history events."""


def _extract_content_and_attachments(index: int, content: Any) -> tuple[str, list[dict[str, Any]]]:
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        raise TranscriptError(f"Item {index} content must be a string or list of parts.")
    text_parts: list[str] = []
    attachments: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            raise TranscriptError(f"Item {index} has a non-object content part.")
        ptype = part.get("type")
        if ptype in ("text", "input_text", "output_text"):
            text_parts.append(str(part.get("text") or ""))
        elif ptype in ("image_url", "input_image"):
            raw_url = part.get("image_url")
            url = raw_url.get("url", "") if isinstance(raw_url, dict) else str(raw_url or "")
            if not url.startswith("data:") or ";base64," not in url:
                raise TranscriptError(
                    "Copilot image inputs must be inline data URLs (data:<mime>;base64,...)."
                )
            head, b64 = url.split(";base64,", 1)
            attachments.append({"type": "blob", "mimeType": head[5:], "data": b64, "displayName": "image"})
        else:
            raise TranscriptError(f"Unsupported content part type: {ptype!r}")
    return "".join(text_parts), attachments


def _parse_tool_calls(index: int, raw_calls: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for call in raw_calls or []:
        if not isinstance(call, dict):
            raise TranscriptError(f"Item {index} has an invalid tool_call entry.")
        fn = call.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
            except ValueError as exc:
                raise TranscriptError(f"Item {index} tool_call arguments are invalid JSON: {exc}") from exc
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = {}
        calls.append({"toolCallId": str(call["id"]), "name": str(fn["name"]), "arguments": parsed_args})
    return calls


def _assistant_events(index: int, content_str: str, raw_calls: Any) -> list[dict[str, Any]]:
    calls = _parse_tool_calls(index, raw_calls)
    events: list[dict[str, Any]] = [
        {
            "type": "assistant.message",
            "data": {"messageId": f"hammer-{index}", "content": content_str, "toolRequests": calls},
        }
    ]
    for call in calls:
        events.append(
            {
                "type": "tool.execution_start",
                "data": {"toolCallId": call["toolCallId"], "toolName": call["name"], "arguments": call["arguments"]},
            }
        )
    return events


def count_inline_images(items: list[dict[str, Any]]) -> int:
    """Count inline image_url/input_image parts across transcript *items*."""
    total = 0
    for item in items:
        content = item.get("content") if isinstance(item, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("image_url", "input_image"):
                total += 1
    return total


def prune_inline_images(items: list[dict[str, Any]], max_inline_images: int) -> tuple[list[dict[str, Any]], int]:
    """Keep only the newest *max_inline_images* inline image parts; replace older ones with text notes.

    Does not mutate *items*. Older image blobs stay recoverable from disk or pre-edit archives.
    ``max_inline_images=0`` prunes all inline image parts.
    """
    if max_inline_images < 0:
        raise ValueError("max_inline_images must be >= 0")
    positions: list[tuple[int, int]] = []
    for item_idx, item in enumerate(items):
        content = item.get("content") if isinstance(item, dict) else None
        if not isinstance(content, list):
            continue
        for part_idx, part in enumerate(content):
            if isinstance(part, dict) and part.get("type") in ("image_url", "input_image"):
                positions.append((item_idx, part_idx))

    drop_count = len(positions) - max_inline_images
    if drop_count <= 0:
        return list(items), 0

    to_drop = set(positions[:drop_count])
    pruned: list[dict[str, Any]] = []
    for item_idx, item in enumerate(items):
        content = item.get("content") if isinstance(item, dict) else None
        if not isinstance(content, list) or not any(item_idx == i for i, _ in to_drop):
            pruned.append(item)
            continue
        new_parts: list[Any] = []
        for part_idx, part in enumerate(content):
            if (item_idx, part_idx) in to_drop:
                new_parts.append(
                    {
                        "type": "text",
                        "text": "[older inline image pruned to stay within max_inline_images; original remains on disk]",
                    }
                )
            else:
                new_parts.append(part)
        pruned.append({**item, "content": new_parts})
    return pruned, drop_count


def items_to_sdk_events(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert editable Chat-Completions-shaped transcript items to SDK import_conversation events."""
    events: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise TranscriptError(f"Item {index} must be a JSON object.")
        role = item.get("role")
        content_str, attachments = _extract_content_and_attachments(index, item.get("content"))

        if role == "user":
            events.append({"type": "user.message", "data": {"content": content_str, "attachments": attachments}})
        elif role == "assistant":
            events.extend(_assistant_events(index, content_str, item.get("tool_calls")))
        elif role == "tool":
            tool_call_id = item.get("tool_call_id")
            if not tool_call_id:
                raise TranscriptError(f"Item {index} with role='tool' is missing tool_call_id.")
            events.append(
                {
                    "type": "tool.execution_complete",
                    "data": {
                        "toolCallId": str(tool_call_id),
                        "success": bool(item.get("success", True)),
                        "result": {"content": content_str},
                    },
                }
            )
        else:
            raise TranscriptError(f"Unsupported transcript role {role!r}; expected user, assistant, or tool.")
    return events


def _parse_items(raw: bytes) -> list[dict[str, Any]]:
    data = json.loads(raw.decode("utf-8-sig"))
    items = data["items"] if isinstance(data, dict) and "items" in data else data
    if not isinstance(items, list):
        raise TranscriptError("transcript.json must contain a list or {'items': [...]}")
    return items


def _parse_edit(raw: bytes, tail: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parse an edited transcript, checking that it converts to SDK events together with *tail*."""
    items = _parse_items(raw)
    if not all(isinstance(i, dict) for i in items):
        raise TranscriptError('expected {"items": [{...}, ...]}')
    items_to_sdk_events(items + tail)
    # Lone surrogates parse as JSON but could not be saved again as UTF-8.
    json.dumps(items, ensure_ascii=False).encode("utf-8")
    return items


def _dangling_call_ids(items: list[dict[str, Any]]) -> list[str]:
    """IDs of tool calls since the last user message that have no result, newest message first."""
    answered = {str(it.get("tool_call_id")) for it in items if it.get("role") == "tool"}
    dangling: list[str] = []
    for item in reversed(items):
        if item.get("role") == "user":
            break
        if item.get("role") != "assistant":
            continue
        for call in item.get("tool_calls") or []:
            cid = str(call.get("id") or "")
            if cid and cid not in answered and cid not in dangling:
                dangling.append(cid)
    return dangling


def _failed_result(call_id: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content, "success": False}


def _with_results_from(good: list[dict[str, Any]], current: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return *good* with each unanswered tool call answered from *current*, or marked incomplete."""
    results = {str(it.get("tool_call_id")): it for it in current if it.get("role") == "tool"}
    return good + [
        results.get(cid) or _failed_result(cid, "[turn failed before completion]") for cid in _dangling_call_ids(good)
    ]


def _call_ids(item: dict[str, Any]) -> set[str]:
    return {str(c.get("id")) for c in item.get("tool_calls") or []}


def _merge_unsaved(items: list[dict[str, Any]], unsaved: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Append the *unsaved* items of a dead turn, skipping calls and results that *items* already has."""
    merged = list(items)
    called = {cid for it in items for cid in _call_ids(it)}
    answered = {str(it.get("tool_call_id")) for it in items if it.get("role") == "tool"}
    results = [it for it in unsaved if it.get("role") == "tool" and str(it.get("tool_call_id")) not in answered]
    # Results of calls that an edit kept go before any calls that have to be added back.
    merged += [it for it in results if str(it.get("tool_call_id")) in called]
    for item in unsaved:
        if item.get("role") == "tool":
            if item in results and str(item.get("tool_call_id")) not in called:
                merged.append(item)
            continue
        missing = [c for c in item.get("tool_calls") or [] if str(c.get("id")) not in called]
        if len(missing) == len(item.get("tool_calls") or []):
            merged.append(item)
        elif missing:
            index = next(i for i, it in enumerate(merged) if _call_ids(it) & _call_ids(item))
            if all(it.get("role") == "tool" for it in merged[index + 1 :]):
                merged[index] = {**merged[index], "tool_calls": [*merged[index]["tool_calls"], *missing]}
            else:
                merged.append({**item, "tool_calls": missing})
    return merged


class TranscriptStore:
    """Maintains transcript.json on disk, detects model edits, and supports rollback."""

    def __init__(self, session_dir: Path) -> None:
        self.session_dir = session_dir
        self.path = session_dir / "transcript.json"
        self.last_good_path = session_dir / ".state" / "transcript.last_good.json"
        self.unsaved_path = session_dir / ".state" / "transcript.unsaved.json"
        self.items: list[dict[str, Any]] = []
        self.saved_sha: str = ""
        self.saved_len: int = 0
        self.edited_pending: bool = False
        self.rejected_raw: bytes | None = None
        self._offline_edit: EditCheck | None = None

    def load_existing(self) -> bool:
        """Load transcript.json from disk if present, without writing anything. Returns True if loaded.

        A file that differs from the last accepted snapshot was edited while Hammer was not
        running. A usable edit is loaded provisionally (``edited_pending``); an unusable one is
        ignored in favor of the snapshot. ``detect_and_adopt_edit`` reports either case once.
        """
        if not self.path.exists():
            return False
        raw = self.path.read_bytes()
        good = self._read_last_good()
        baseline = _parse_items(raw) if good is None else good
        self._offline_edit = None
        self.rejected_raw = None
        self.edited_pending = False
        self.items = baseline
        if good is not None:
            try:
                self.items = _parse_edit(raw, [])
            except Exception as exc:
                self.rejected_raw = raw
                self._offline_edit = EditCheck(True, False, len(good), len(good), error=str(exc))
            else:
                if self.items != good:
                    self.edited_pending = True
                    self._offline_edit = EditCheck(True, True, len(good), len(self.items))
        self.saved_sha = sha256_bytes(raw)
        self.saved_len = len(self.items)
        return True

    def _read_last_good(self) -> list[dict[str, Any]] | None:
        try:
            return _parse_edit(self.last_good_path.read_bytes(), [])
        except Exception:
            # Missing or unreadable: there is no snapshot to fall back to.
            return None

    def save(self, *, mark_good: bool = True) -> None:
        """Write current items to transcript.json and optionally snapshot last_good."""
        raw = write_json_atomic(self.path, {"items": self.items})
        self.saved_sha = sha256_bytes(raw)
        self.saved_len = len(self.items)
        if mark_good and not self.edited_pending:
            self.last_good_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.path, self.last_good_path)
        if _dangling_call_ids(self.items):
            self.checkpoint_unsaved()
        else:
            self.unsaved_path.unlink(missing_ok=True)

    def checkpoint_unsaved(self, pending: list[dict[str, Any]] | None = None) -> None:
        """Record unfinished calls and items not in transcript.json yet, so a crash cannot hide tools that ran.

        They are kept outside transcript.json because a running command may be editing that file.
        """
        dangling = set(_dangling_call_ids(self.items))
        unfinished = (i for i, it in enumerate(self.items) if _call_ids(it) & dangling)
        start = min(next(unfinished, self.saved_len), self.saved_len)
        write_json_atomic(self.unsaved_path, {"items": self.items[start:] + (pending or [])})

    def recover_unsaved(self) -> None:
        """Add back items checkpointed by a turn that died, also to the snapshot a pending edit may roll back to."""
        try:
            unsaved = _parse_edit(self.unsaved_path.read_bytes(), [])
        except Exception:
            # Missing or unreadable: nothing to recover.
            return
        if self.edited_pending and (good := self._read_last_good()) is not None:
            write_json_atomic(self.last_good_path, {"items": _merge_unsaved(good, unsaved)})
        self.items = _merge_unsaved(self.items, unsaved)

    def append_user(self, content: str) -> None:
        self.items.append({"role": "user", "content": content})

    def record_prompt(self, content: str) -> None:
        """Append and persist a user prompt, including to the snapshot a provisional edit may roll back to."""
        if self.edited_pending:
            good = self._read_last_good()
            if good is not None:
                good = _with_results_from(good, self.items)
                write_json_atomic(self.last_good_path, {"items": [*good, {"role": "user", "content": content}]})
        self.append_user(content)
        self.save(mark_good=True)

    def append_assistant(self, content: str, tool_calls: list[dict[str, Any]] | None = None) -> None:
        entry: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            entry["tool_calls"] = tool_calls
        self.items.append(entry)

    def append_tool_result(self, tool_call_id: str, content: str, *, success: bool = True) -> None:
        self.items.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": content,
                "success": success,
            }
        )

    def close_dangling_tool_calls(self, content: str) -> int:
        """Append a failed tool result for every assistant tool call that has no result yet.

        Used after a user interrupt so the transcript stays a valid tool-call sequence.
        Returns the number of synthetic results appended.
        """
        dangling = _dangling_call_ids(self.items)
        self.items.extend(_failed_result(cid, content) for cid in dangling)
        return len(dangling)

    def _next_archive_path(self, label: str) -> Path:
        outputs_dir = self.session_dir / "log" / "outputs"
        outputs_dir.mkdir(parents=True, exist_ok=True)
        matches = (_ARCHIVE_NAME_RE.match(entry.name) for entry in outputs_dir.iterdir())
        highest = max((int(m.group(2)) for m in matches if m and m.group(1) == label), default=0)
        return outputs_dir / f"transcript-{label}-{highest + 1:03d}.json"

    def _archive_pre_edit_snapshot(self, before_items: list[dict[str, Any]]) -> Path:
        """Archive the pre-edit transcript under log/outputs/ so pruned facts stay re-observable."""
        archive = self._next_archive_path("edit")
        write_json_atomic(archive, {"items": before_items})
        return archive

    def archive_rejected(self) -> Path | None:
        """Keep an unusable transcript.json byte for byte before the next save overwrites it."""
        if self.rejected_raw is None:
            return None
        archive = self._next_archive_path("rejected")
        archive.write_bytes(self.rejected_raw)
        self.rejected_raw = None
        return archive

    def detect_and_adopt_edit(self) -> EditCheck:
        """Check if transcript.json changed on disk; adopt valid edits while keeping in-turn tail."""
        if not self.path.exists():
            return EditCheck(edited=False, valid=True, items_before=len(self.items), items_after=len(self.items))
        raw = self.path.read_bytes()
        current_sha = sha256_bytes(raw)
        offline, self._offline_edit = self._offline_edit, None
        if offline is not None and offline.valid:
            # The snapshot is the only copy of the original history, even if the file changed again since.
            offline.archive_path = self._archive_pre_edit_snapshot(self._read_last_good() or [])
        if current_sha == self.saved_sha:
            if offline is not None:
                return offline
            return EditCheck(edited=False, valid=True, items_before=len(self.items), items_after=len(self.items))

        before_items = list(self.items[: self.saved_len])
        tail = self.items[self.saved_len :]
        before_count = self.saved_len
        try:
            # Validate SDK conversion up front so broken edits are rejected before reloading the session.
            edited_items = _parse_edit(raw, tail)
        except Exception as exc:
            self.saved_sha = current_sha
            self.rejected_raw = raw
            return EditCheck(
                edited=True,
                valid=False,
                items_before=before_count,
                items_after=before_count,
                tail_kept=len(tail),
                error=str(exc),
            )

        archive_path = (offline and offline.archive_path) or self._archive_pre_edit_snapshot(before_items)
        self.items = edited_items + tail
        self.saved_sha = current_sha
        self.edited_pending = True
        self.rejected_raw = None
        return EditCheck(
            edited=True,
            valid=True,
            items_before=before_count,
            items_after=len(edited_items),
            tail_kept=len(tail),
            archive_path=archive_path,
        )

    def mark_edit_accepted(self) -> None:
        self.edited_pending = False
        self.save(mark_good=True)

    def rollback_last_good(self) -> bool:
        """Restore the last accepted snapshot after an API rejection.

        The rejected transcript is archived, and results of tools that finished after the
        snapshot was taken are carried over so completed work is not lost.
        """
        good = self._read_last_good()
        if good is None:
            return False
        write_json_atomic(self._next_archive_path("rejected"), {"items": self.items})
        self.items = _with_results_from(good, self.items)
        self.edited_pending = False
        self.save(mark_good=True)
        return True
