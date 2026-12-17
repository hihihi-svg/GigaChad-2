#!/usr/bin/env python3
"""Stream/save all Team 11 clips to LittleFS; verify CRCs after a power cycle.

From the EdgeAI_2 project root:
  python experiments/mission4/stream_and_save_all.py
  python experiments/mission4/stream_and_save_all.py --verify-only

Close Arduino Serial Monitor first. Existing matching clips are skipped; mismatches
stop the run to avoid overwriting data.
"""
from __future__ import annotations
import argparse
import csv
import re
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from team_audio import clip_list, get_clip
from board_link import Board

TEAM = 11
PORT = "COM9"
BAUD = 921600
FS = 16000
WIN, HOP, NFFT, MELS, MFCC = 480, 320, 512, 40, 0
SAMPLES_PER_PACKET = 320
SPEED = 1.0
CLIP_BYTES = FS * 2
MANIFEST = ROOT / "results" / "mission4" / "reports" / "flash_crc_manifest_live.csv"


def source_payload(clip_id: int) -> bytes:
    audio = np.asarray(
        get_clip(team=TEAM, clip_id=clip_id, fs=FS, antialias=True),
        dtype=np.float32,
    ).reshape(-1)
    if len(audio) != FS:
        raise RuntimeError(f"Clip {clip_id}: expected {FS} samples, got {len(audio)}")
    samples = np.clip(np.rint(audio), -32768, 32767).astype("<i2")
    payload = samples.tobytes()
    if len(payload) != CLIP_BYTES:
        raise RuntimeError(f"Clip {clip_id}: expected {CLIP_BYTES} bytes, got {len(payload)}")
    return payload


def board_crc(board: Board, clip_id: int) -> dict:
    return board.crc(str(clip_id))


def validate_stream(result: dict, clip_id: int) -> None:
    summary = result.get("board") or {}
    expected_features = 1 + (FS - WIN) // HOP
    errors = []
    if result.get("packets_sent") != FS // SAMPLES_PER_PACKET:
        errors.append(f"packets_sent={result.get('packets_sent')}")
    if len(result.get("features", [])) != expected_features:
        errors.append(f"features={len(result.get('features', []))}")
    if result.get("lost_features", 0) != 0:
        errors.append(f"lost_features={result.get('lost_features')}")
    if result.get("bad_crc_back", 0) != 0:
        errors.append(f"bad_crc_back={result.get('bad_crc_back')}")
    for key in ("bad_crc", "bad_len", "seq_gaps", "dup", "store_full", "uart_errors"):
        if summary.get(key) not in (None, 0):
            errors.append(f"{key}={summary.get(key)}")
    if summary.get("samples") not in (None, FS):
        errors.append(f"samples={summary.get('samples')}")
    if summary.get("stored") not in (None, CLIP_BYTES):
        errors.append(f"stored={summary.get('stored')}")
    if summary.get("features") not in (None, expected_features):
        errors.append(f"board_features={summary.get('features')}")
    if summary.get("where") not in (None, "psram"):
        errors.append(f"where={summary.get('where')}")
    if errors:
        raise RuntimeError(f"Clip {clip_id} stream validation failed: " + ", ".join(errors))


def save_manifest_row(writer, handle, clip_id, label, payload_size, crc):
    writer.writerow({
        "clip_id": clip_id,
        "label": label,
        "bytes": payload_size,
        "crc32": f"{crc:08x}",
    })
    handle.flush()


def stream_and_save(board: Board, clips) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists():
        raise FileExistsError(
            f"Refusing to overwrite {MANIFEST}. Rename the old manifest first."
        )
    with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["clip_id", "label", "bytes", "crc32"])
        writer.writeheader()
        handle.flush()

        for index, (clip_id, label) in enumerate(clips, start=1):
            payload = source_payload(clip_id)
            host_crc = zlib.crc32(payload) & 0xFFFFFFFF
            existing = board_crc(board, clip_id)

            if existing.get("n"):
                if existing.get("n") != len(payload) or existing.get("crc") != host_crc:
                    raise RuntimeError(
                        f"Clip {clip_id} exists on flash but differs from the local source. "
                        "Stopped to avoid overwriting it."
                    )
                save_manifest_row(writer, handle, clip_id, label, len(payload), host_crc)
                print(f"[{index:03d}/144] clip {clip_id:03d}: already saved, CRC matches; skipped")
                continue

            print(f"[{index:03d}/144] streaming clip {clip_id:03d} ({label}) ...")
            result = board.stream(
                payload, fs=FS, fmt="i16", scale=1.0,
                win=WIN, hop=HOP, nfft=NFFT, mels=MELS, mfcc=MFCC,
                feat=True, store="psram", max_bytes=len(payload),
                speed=SPEED, samples_per_packet=SAMPLES_PER_PACKET,
            )
            validate_stream(result, clip_id)

            reply = board.cmd(f"SAVE {clip_id}")
            if not reply.startswith("OK SAVE"):
                raise RuntimeError(f"SAVE failed for clip {clip_id}: {reply!r}")
            match = re.search(r"\bcrc=([0-9a-fA-F]+)", reply)
            if not match:
                raise RuntimeError(f"Cannot parse SAVE CRC for clip {clip_id}: {reply!r}")
            saved_crc = int(match.group(1), 16)
            check = board_crc(board, clip_id)
            if check.get("n") != len(payload) or check.get("crc") != saved_crc:
                raise RuntimeError(f"Immediate flash CRC check failed for clip {clip_id}: {check}")
            if saved_crc != host_crc:
                raise RuntimeError(
                    f"Clip {clip_id} differs from source: host={host_crc:08x}, "
                    f"flash={saved_crc:08x}"
                )

            save_manifest_row(writer, handle, clip_id, label, len(payload), saved_crc)
            print(
                f"    saved {len(payload)} bytes; CRC={saved_crc:08x}; "
                f"features={len(result.get('features', []))}; loss=0"
            )

    print("\nAll clips processed.")
    print(f"Board INFO: {board.info()}")
    print(f"Manifest: {MANIFEST}")


def verify_after_power_cycle(board: Board) -> None:
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}. Run the save mode first.")
    checked = 0
    failures = []
    with MANIFEST.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            clip_id = int(row["clip_id"])
            expected_size = int(row["bytes"])
            expected_crc = int(row["crc32"], 16)
            actual = board_crc(board, clip_id)
            if actual.get("n") != expected_size or actual.get("crc") != expected_crc:
                failures.append(
                    f"{clip_id:03d}: expected {expected_size} bytes/{expected_crc:08x}; "
                    f"got {actual}"
                )
            checked += 1
            if checked % 24 == 0:
                print(f"Checked {checked}/144 clips ...")
    print(f"\nPower-cycle verification: {checked - len(failures)}/{checked} PASS")
    if failures:
        for failure in failures:
            print("  " + failure)
        raise SystemExit(1)
    print("All saved clip sizes and CRC32 values match the pre-power-cycle manifest.")
    print(f"Board INFO: {board.info()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    board = None
    try:
        print(f"Connecting to {PORT} at {BAUD} baud ...")
        board = Board(PORT, baud=BAUD)
        print(f"Board INFO: {board.info()}")
        if args.verify_only:
            verify_after_power_cycle(board)
        else:
            clips = clip_list(TEAM)
            if len(clips) != 144:
                raise RuntimeError(f"Expected 144 clips, found {len(clips)}")
            stream_and_save(board, clips)
    finally:
        if board is not None:
            board.close()


if __name__ == "__main__":
    main()
