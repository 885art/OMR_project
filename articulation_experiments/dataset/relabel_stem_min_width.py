#!/usr/bin/env python3
"""Build a new sharded YOLO dataset whose stem boxes have a minimum width.

Only labels change.  Tile images are reused from the source dataset through one
directory link per chunk (``chunks/<key>/images``), so the 179 GB of PNG tiles
are neither copied nor re-cut.  The source dataset is opened read-only.

Each stem box narrower than ``--minimum-stem-width-pixels`` is widened around
its center inside the tile (shifted back inside the tile at the edges).  Every
other label line is written byte-for-byte unchanged.

The output keeps the layout that ``convert_deepscores_complete_sharded.py``
writes (``chunks/``, ``train.txt``, ``val.txt``, ``dataset.yaml``,
``statistics.json``, ``validation_report.json``), so it can be used as
``ALL136_DATASET`` for ``server/train_yolov9_all136.sh``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DONE_MARKER = "stem_relabel_done.json"
LABEL_FORMAT = "{:.8f}"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_text_atomic(path: Path, content: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def link_directory(target: Path, link: Path) -> None:
    """Create a directory link; fall back to an NTFS junction on Windows."""
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi

        _winapi.CreateJunction(str(target), str(link))


def remove_directory_link(link: Path) -> None:
    """Delete a symlink/junction without touching what it points to."""
    if not os.path.lexists(link):
        return
    if link.is_symlink():
        link.unlink()
    elif os.name == "nt":
        os.readlink(link)  # raises if this is a real directory, not a junction
        os.rmdir(link)
    else:
        raise RuntimeError(f"{link} is a real directory, not a link; refusing to delete")
    if os.path.lexists(link):
        raise RuntimeError(f"Could not remove link {link}")


def widen_line(line: str, stem_class: int, minimum_width: float) -> tuple[str, bool]:
    fields = line.split()
    if len(fields) != 5:
        raise ValueError(f"Bad label field count: {line!r}")
    if int(fields[0]) != stem_class:
        return line, False
    x, y, w, h = (float(value) for value in fields[1:])
    if w >= minimum_width:
        return line, False
    width = min(minimum_width, 1.0)
    x1 = x - width / 2.0
    x2 = x + width / 2.0
    if x1 < 0.0:
        x2 -= x1
        x1 = 0.0
    if x2 > 1.0:
        x1 -= x2 - 1.0
        x2 = 1.0
    values = ((x1 + x2) / 2.0, y, x2 - x1, h)
    return f"{fields[0]} " + " ".join(LABEL_FORMAT.format(v) for v in values), True


def check_line(line: str, class_count: int) -> int:
    fields = line.split()
    if len(fields) != 5:
        raise ValueError(f"Bad label field count: {line!r}")
    class_id = int(fields[0])
    values = [float(value) for value in fields[1:]]
    if not 0 <= class_id < class_count:
        raise ValueError(f"Class out of range: {line!r}")
    if not all(0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"Box outside normalized range: {line!r}")
    if values[2] <= 0.0 or values[3] <= 0.0:
        raise ValueError(f"Nonpositive box: {line!r}")
    return class_id


def relabel_chunk(
    source_chunk: Path,
    output_chunk: Path,
    stem_class: int,
    minimum_width: float,
    class_count: int,
) -> dict[str, Any]:
    """Rewrite one chunk's labels.  Safe to re-run: unfinished chunks restart."""
    marker = output_chunk / DONE_MARKER
    if marker.is_file():
        return load_json(marker)
    if output_chunk.exists():
        # Remove the images link itself first so rmtree can never reach the
        # source tiles through it.
        remove_directory_link(output_chunk / "images")
        shutil.rmtree(output_chunk)
    output_chunk.mkdir(parents=True)

    source_labels = source_chunk / "labels"
    temporary_labels = output_chunk / "labels.partial"
    lines_total = 0
    stems_total = 0
    stems_widened = 0
    files = 0
    class_counts: Counter[int] = Counter()
    for split_dir in sorted(p for p in source_labels.iterdir() if p.is_dir()):
        out_dir = temporary_labels / split_dir.name
        out_dir.mkdir(parents=True)
        for label_path in sorted(split_dir.glob("*.txt")):
            original = label_path.read_text(encoding="utf-8").splitlines()
            rewritten = []
            for line in original:
                new_line, changed = widen_line(line, stem_class, minimum_width)
                class_id = check_line(new_line, class_count)
                class_counts[class_id] += 1
                if class_id == stem_class:
                    stems_total += 1
                    stems_widened += int(changed)
                rewritten.append(new_line)
            lines_total += len(original)
            files += 1
            (out_dir / label_path.name).write_text(
                "".join(f"{line}\n" for line in rewritten), encoding="utf-8", newline="\n"
            )
    os.replace(temporary_labels, output_chunk / "labels")
    link_directory((source_chunk / "images").resolve(), output_chunk / "images")
    record = {
        "schema_version": SCHEMA_VERSION,
        "source_chunk": str(source_chunk),
        "label_files": files,
        "label_lines": lines_total,
        "stem_boxes": stems_total,
        "stem_boxes_widened": stems_widened,
        "class_instances": {str(k): v for k, v in sorted(class_counts.items())},
    }
    write_json_atomic(marker, record)
    return record


def remap_index(source_index: Path, source_root: Path, output_root: Path) -> tuple[str, int]:
    """Point every image path in train.txt/val.txt at the output dataset."""
    resolved_root = source_root.resolve()
    lines = []
    for raw in source_index.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        path = Path(raw)
        for root in (resolved_root, source_root):
            try:
                relative = path.relative_to(root)
                break
            except ValueError:
                continue
        else:
            raise ValueError(f"{source_index}: path outside source dataset: {raw}")
        lines.append((output_root / relative).as_posix())
    return "".join(f"{line}\n" for line in lines), len(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dataset", type=Path, required=True,
                        help="Existing sharded dataset (read only)")
    parser.add_argument("--output-dataset", type=Path, required=True,
                        help="New dataset folder; must not be the source")
    parser.add_argument("--stem-class-id", type=int, default=41)
    parser.add_argument("--minimum-stem-width-pixels", type=float, default=4.0)
    parser.add_argument("--tile-size", type=int,
                        help="Defaults to the tile size recorded in the source statistics.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.minimum_stem_width_pixels <= 0:
        parser.error("--minimum-stem-width-pixels must be positive")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source_root = args.source_dataset.expanduser().absolute()
    output_root = args.output_dataset.expanduser().absolute()
    resolved_source, resolved_output = source_root.resolve(), output_root.resolve()
    if resolved_output == resolved_source or resolved_source in resolved_output.parents:
        raise SystemExit("--output-dataset must be outside --source-dataset")
    for required in ("statistics.json", "dataset.yaml", "train.txt", "val.txt", "chunks"):
        if not (source_root / required).exists():
            raise SystemExit(f"Source dataset is missing {required}")

    statistics = load_json(source_root / "statistics.json")
    tile_size = args.tile_size or int(statistics["configuration"]["tile_size"])
    class_count = int(statistics["class_count"])
    names_yaml = (source_root / "dataset.yaml").read_text(encoding="utf-8")
    minimum_width = args.minimum_stem_width_pixels / tile_size

    output_root.mkdir(parents=True, exist_ok=True)
    chunk_keys = sorted(p.name for p in (source_root / "chunks").iterdir() if p.is_dir())
    print(f"Source: {source_root}\nOutput: {output_root}\nChunks: {len(chunk_keys)}  "
          f"stem class {args.stem_class_id}  min width {args.minimum_stem_width_pixels}px "
          f"of {tile_size}px tiles", flush=True)

    records: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                relabel_chunk,
                source_root / "chunks" / key,
                output_root / "chunks" / key,
                args.stem_class_id,
                minimum_width,
                class_count,
            ): key
            for key in chunk_keys
        }
        for done, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            records[key] = future.result()
            print(f"[{done}/{len(chunk_keys)}] {key}: "
                  f"{records[key]['stem_boxes_widened']}/{records[key]['stem_boxes']} stems widened",
                  flush=True)

    index_counts = {}
    for split in ("train", "val"):
        content, count = remap_index(source_root / f"{split}.txt", source_root, output_root)
        write_text_atomic(output_root / f"{split}.txt", content)
        index_counts[split] = count
    yaml_lines = names_yaml.splitlines()
    yaml_lines = [f"path: {output_root.as_posix()}" if line.startswith("path:") else line
                  for line in yaml_lines]
    write_text_atomic(output_root / "dataset.yaml", "\n".join(yaml_lines) + "\n")

    # Instance counts per class must be unchanged: only stem widths move.
    source_counts: Counter[str] = Counter()
    for split_stats in statistics["splits"].values():
        source_counts.update({k: int(v) for k, v in split_stats["class_tile_instances"].items()})
    new_counts: Counter[str] = Counter()
    for record in records.values():
        new_counts.update(record["class_instances"])
    mismatched = sorted(k for k in set(source_counts) | set(new_counts)
                        if source_counts[k] != new_counts[k])
    if mismatched:
        raise SystemExit(f"Class instance counts changed for classes {mismatched[:10]}")
    expected_tiles = {s: int(statistics["splits"][s]["tile_count"]) for s in ("train", "val")}
    if index_counts != expected_tiles:
        raise SystemExit(f"Index size {index_counts} != source tile counts {expected_tiles}")

    summary = {
        "stem_class_id": args.stem_class_id,
        "minimum_stem_width_pixels": args.minimum_stem_width_pixels,
        "tile_size": tile_size,
        "stem_boxes": sum(r["stem_boxes"] for r in records.values()),
        "stem_boxes_widened": sum(r["stem_boxes_widened"] for r in records.values()),
        "label_lines": sum(r["label_lines"] for r in records.values()),
        "label_files": sum(r["label_files"] for r in records.values()),
    }
    now = datetime.now(timezone.utc).isoformat()
    new_statistics = dict(statistics)
    new_statistics["generated_at_utc"] = now
    new_statistics["stem_relabel"] = {
        "source_dataset": str(source_root),
        "tool": Path(__file__).name,
        **summary,
        "note": "Images are linked from the source dataset; only labels were rewritten.",
    }
    write_json_atomic(output_root / "statistics.json", new_statistics)
    write_json_atomic(output_root / "validation_report.json", {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": now,
        "passed": True,
        "dataset_root": str(output_root),
        "source_dataset": str(source_root),
        "class_count": class_count,
        "checks_performed": [
            "label_field_count_equals_5",
            "class_id_in_range",
            "normalized_bbox_values_in_0_to_1",
            "positive_bbox_width_and_height",
            "per_class_instance_counts_equal_source",
            "train_val_index_sizes_equal_source_tile_counts",
        ],
        "stem_relabel": summary,
        "splits": statistics["splits"],
    })
    print(json.dumps(summary, indent=1))
    print(f"STEM RELABEL DATASET READY: {output_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
