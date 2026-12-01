import json
import sys
import tempfile
import unittest
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
sys.path.insert(0, str(DATASET_DIR))

from convert_deepscores_to_yolo import expand_bbox_to_minimum_width  # noqa: E402
from tile_utils import BBox  # noqa: E402
import relabel_stem_min_width as relabel  # noqa: E402


class ExpandBBoxToMinimumWidthTest(unittest.TestCase):
    def test_widens_around_center(self):
        box, changed = expand_bbox_to_minimum_width(BBox(100.0, 10.0, 101.0, 60.0), 4.0, 500.0)
        self.assertTrue(changed)
        self.assertAlmostEqual(box.x1, 98.5)
        self.assertAlmostEqual(box.x2, 102.5)
        self.assertEqual((box.y1, box.y2), (10.0, 60.0))

    def test_keeps_box_inside_image(self):
        left, _ = expand_bbox_to_minimum_width(BBox(0.0, 0.0, 1.0, 5.0), 4.0, 500.0)
        right, _ = expand_bbox_to_minimum_width(BBox(499.0, 0.0, 500.0, 5.0), 4.0, 500.0)
        self.assertEqual((left.x1, left.x2), (0.0, 4.0))
        self.assertEqual((right.x1, right.x2), (496.0, 500.0))

    def test_no_change_when_wide_enough_or_disabled(self):
        wide = BBox(10.0, 0.0, 16.0, 5.0)
        self.assertEqual(expand_bbox_to_minimum_width(wide, 4.0, 500.0), (wide, False))
        thin = BBox(10.0, 0.0, 11.0, 5.0)
        self.assertEqual(expand_bbox_to_minimum_width(thin, 0.0, 500.0), (thin, False))


class RelabelLineTest(unittest.TestCase):
    MIN = 4 / 1024

    def test_widens_stem_only(self):
        line, changed = relabel.widen_line("41 0.50000000 0.50000000 0.00097656 0.05000000", 41, self.MIN)
        self.assertTrue(changed)
        self.assertEqual(line, "41 0.50000000 0.50000000 0.00390625 0.05000000")
        other = "1 0.50000000 0.50000000 0.00097656 0.00195312"
        self.assertEqual(relabel.widen_line(other, 41, self.MIN), (other, False))

    def test_shifts_inside_tile_at_edge(self):
        line, _ = relabel.widen_line("41 0.00048828 0.50000000 0.00097656 0.05000000", 41, self.MIN)
        x, w = (float(v) for v in line.split()[1:4:2])
        self.assertAlmostEqual(x - w / 2, 0.0, places=7)
        self.assertAlmostEqual(w, self.MIN, places=7)


class RelabelDatasetTest(unittest.TestCase):
    def _make_source(self, root: Path) -> None:
        lines = {
            "train": ["41 0.50000000 0.50000000 0.00097656 0.05000000",
                      "1 0.20000000 0.20000000 0.02000000 0.00195312"],
            "val": ["41 0.30000000 0.30000000 0.00500000 0.05000000"],
        }
        index = {}
        for split, key in (("train", "train_000"), ("val", "val_000")):
            images = root / "chunks" / key / "images" / split
            labels = root / "chunks" / key / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            (images / "a.png").write_bytes(b"png")
            (labels / "a.txt").write_text("\n".join(lines[split]) + "\n", encoding="utf-8")
            index[split] = (images / "a.png").resolve().as_posix()
            (root / f"{split}.txt").write_text(index[split] + "\n", encoding="utf-8")
        (root / "dataset.yaml").write_text(
            f"path: {root.as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n  0: a\n", encoding="utf-8"
        )
        counts = {"train": {"1": 1, "41": 1}, "val": {"41": 1}}
        (root / "statistics.json").write_text(json.dumps({
            "class_count": 136,
            "configuration": {"tile_size": 1024},
            "splits": {s: {"tile_count": 1, "class_tile_instances": counts[s]} for s in counts},
        }), encoding="utf-8")

    def test_builds_linked_dataset_without_touching_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "output"
            self._make_source(source)
            before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}

            self.assertEqual(relabel.main(["--source-dataset", str(source),
                                           "--output-dataset", str(output), "--workers", "1"]), 0)

            after = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
            self.assertEqual(before, after)
            train_label = (output / "chunks/train_000/labels/train/a.txt").read_text().splitlines()
            self.assertEqual(train_label[0], "41 0.50000000 0.50000000 0.00390625 0.05000000")
            self.assertEqual(train_label[1], "1 0.20000000 0.20000000 0.02000000 0.00195312")
            val_label = (output / "chunks/val_000/labels/val/a.txt").read_text().splitlines()
            self.assertEqual(val_label, ["41 0.30000000 0.30000000 0.00500000 0.05000000"])
            self.assertEqual((output / "chunks/train_000/images/train/a.png").read_bytes(), b"png")
            indexed = (output / "train.txt").read_text().strip()
            self.assertEqual(Path(indexed), output / "chunks/train_000/images/train/a.png")
            report = json.loads((output / "validation_report.json").read_text())
            self.assertTrue(report["passed"])
            self.assertEqual(report["stem_relabel"]["stem_boxes_widened"], 1)

            # Re-running is a no-op for finished chunks.
            self.assertEqual(relabel.main(["--source-dataset", str(source),
                                           "--output-dataset", str(output), "--workers", "1"]), 0)

    def test_rejects_output_inside_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source"
            self._make_source(source)
            with self.assertRaises(SystemExit):
                relabel.main(["--source-dataset", str(source),
                              "--output-dataset", str(source / "inner")])


if __name__ == "__main__":
    unittest.main()
