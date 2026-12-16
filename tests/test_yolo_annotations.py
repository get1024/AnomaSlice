"""Regression checks for YOLO TXT labels across parsing, discovery, comparison, metrics, export, and UI."""

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QGraphicsRectItem, QMessageBox

from annotation_store import LabelCatalog
from app_window import MainWindow
from comparison_dialog import ComparisonDialog
from comparison_paths import ComparisonSources
from dataset_metrics import DatasetMetricsScan
from export_dialog import ExportOptions
from image_dataset import label_dataset_root, scan_folder
from xml_annotations import AnnotationXml
from yolo_annotations import AnnotationTxt, load_yolo_class_names


def _save_image(path, width=1024, height=1024, color="black"):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = QImage(width, height, QImage.Format_RGB32)
    image.fill(QColor(color))
    assert image.save(str(path)), f"Failed to write test image {path}"
    return path


class YoloTxtUnitTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.catalog = LabelCatalog.defaults()

    def test_parse_reference_five_and_six_column_lines_and_empty_file(self):
        path = self.root / "sample.txt"
        raw = (
            "2 0.238830 0.409505 0.137455 0.108820\r\n"
            "1 0.964204 0.943299 0.071593 0.113402 0.8750\r\n"
        ).encode("utf-8-sig")
        path.write_bytes(raw)
        doc = AnnotationXml.open_path(path, image_size=(1024, 1024), catalog=self.catalog)
        self.assertIsInstance(doc, AnnotationTxt)
        self.assertTrue(doc.exists)
        self.assertEqual(len(doc.boxes), 2)
        self.assertEqual(doc.boxes[0]["label"], "污渍")
        self.assertEqual(doc.boxes[0]["confidence"], "")
        self.assertAlmostEqual(doc.boxes[0]["bbox"][0], (0.238830 - 0.137455 / 2) * 1024, places=5)
        self.assertAlmostEqual(doc.boxes[0]["bbox"][2], 0.137455 * 1024, places=5)
        self.assertEqual(doc.boxes[1]["label"], "划痕")
        self.assertEqual(doc.boxes[1]["confidence"], "0.8750")

        # Unchanged save is a no-op; byte content is untouched.
        original = [dict(doc.boxes[0]), dict(doc.boxes[1])]
        doc.save(doc.boxes, catalog=self.catalog)
        self.assertEqual(path.read_bytes(), raw)

        # Rename preserves normalized coordinates, confidence, CRLF, and UTF-8 BOM.
        edited = [dict(doc.boxes[0]), {**doc.boxes[1], "label": "掉漆"}]
        doc.save(edited, catalog=self.catalog)
        saved = path.read_bytes()
        self.assertTrue(saved.startswith(b"\xef\xbb\xbf"))
        self.assertIn(b"\r\n", saved)
        self.assertEqual(
            saved.decode("utf-8-sig"),
            "2 0.238830 0.409505 0.137455 0.108820\r\n"
            "0 0.964204 0.943299 0.071593 0.113402 0.8750\r\n",
        )

        # Deleting all boxes removes the file; undoing restores the exact original lines, CRLF, and BOM.
        doc.save([], catalog=self.catalog)
        self.assertFalse(path.exists())
        self.assertFalse(doc.exists)
        self.assertEqual(doc.boxes, [])
        doc.save(original, catalog=self.catalog)
        self.assertEqual(path.read_bytes(), raw)

        # Existing 0-byte file opens with 0 boxes and is deleted when explicitly saved with 0 boxes.
        empty = self.root / "empty.txt"
        empty.write_bytes(b"")
        empty_doc = AnnotationXml.open_path(empty, image_size=(1024, 1024), catalog=self.catalog)
        self.assertTrue(empty_doc.exists)
        self.assertEqual(empty_doc.boxes, [])
        empty_doc.save([], catalog=self.catalog)
        self.assertFalse(empty.exists())

    def test_metadata_classes_txt_and_all_yaml_formats(self):
        # Block mapping dataset.yaml at YOLO root
        ds = self.root / "ds_map"
        lbl = ds / "labels" / "test" / "a.txt"
        lbl.parent.mkdir(parents=True)
        (ds / "dataset.yaml").write_text(
            "path: /tmp/ds\nnames:\n  0: drop_paint # paint\n  1: 'scratch'\n  2: \"stain\"\n  3: foreign_object\n",
            encoding="utf-8",
        )
        lbl.write_text("0 0.5 0.5 0.2 0.2\n3 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        doc = AnnotationXml.open_path(lbl, image_size=(100, 100), catalog=self.catalog)
        self.assertEqual([b["label"] for b in doc.boxes], ["掉漆", "foreign_object"])
        doc.save([
            {"label": "掉漆", "bbox": [10, 20, 30, 40]},
            {"label": "foreign_object", "bbox": [40, 40, 20, 20]},
        ], catalog=self.catalog)
        self.assertEqual(
            lbl.read_text(encoding="utf-8").splitlines(),
            ["0 0.250000 0.400000 0.300000 0.400000", "3 0.500000 0.500000 0.200000 0.200000"],
        )

        # Block sequence, inline list, inline dict, and classes.txt
        variants = [
            ("seq", "data.yaml", "names:\n  - alpha\n  - beta\n", {0: "alpha", 1: "beta"}),
            ("list", "dataset.yml", "names: ['fod_screw', \"fod_washer\"] # comment\n",
             {0: "fod_screw", 1: "fod_washer"}),
            ("dict", "data.yml", "names: {0: cls_a, 2: 'cls_c'}\n", {0: "cls_a", 2: "cls_c"}),
            ("classes", "classes.txt", "裂纹\n气泡\n", {0: "裂纹", 1: "气泡"}),
        ]
        for folder_name, meta_name, content, expected in variants:
            with self.subTest(variant=folder_name):
                base = self.root / folder_name
                target = base / "labels" / "x.txt"
                target.parent.mkdir(parents=True)
                (base / meta_name).write_text(content, encoding="utf-8")
                self.assertEqual(load_yolo_class_names(target), expected)

    def test_custom_empty_and_out_of_range_catalog_mappings(self):
        path = self.root / "box.txt"
        path.write_text("0 0.5 0.5 0.2 0.2\n5 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        doc = AnnotationXml.open_path(path, image_size=(100, 100), catalog=self.catalog)
        self.assertEqual([b["label"] for b in doc.boxes], ["掉漆", "5"])

        empty_doc = AnnotationXml.open_path(path, image_size=(100, 100), catalog=LabelCatalog([]))
        self.assertEqual([b["label"] for b in empty_doc.boxes], ["0", "5"])
        empty_doc.save([{"label": "7", "bbox": [10, 10, 20, 20]}], catalog=LabelCatalog([]))
        self.assertEqual(path.read_text(encoding="utf-8").strip(), "7 0.200000 0.200000 0.200000 0.200000")

        # Unmappable free text is rejected without overwriting the file.
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "整数类别编号"):
            empty_doc.save([{"label": "待定1", "bbox": [10, 10, 20, 20]}], catalog=self.catalog)
        self.assertEqual(path.read_bytes(), before)

    def test_malformed_and_concurrently_modified_txt_is_never_overwritten(self):
        path = self.root / "bad.txt"
        for payload in (
            b"\xff\xfe",
            b"not valid yolo\n",
            b"0 0.5 0.5 0.1\n",
            b"-1 0.5 0.5 0.1 0.1\n",
            b"0 120 340 50 60\n",
            b"0 0.5 0.5 0 0.1\n",
            b"0 0.5 0.5 nan 0.1\n",
            b"0 0.5 0.5 0.1 0.1 badconf\n",
        ):
            with self.subTest(payload=payload):
                path.write_bytes(payload)
                with self.assertRaises(ValueError):
                    AnnotationXml.open_path(path, image_size=(100, 100), catalog=self.catalog)
                self.assertEqual(path.read_bytes(), payload)

        # Concurrent modification guard
        target = self.root / "concurrent.txt"
        first = AnnotationXml.open_path(target, image_size=(100, 100), catalog=self.catalog)
        second = AnnotationXml.open_path(target, image_size=(100, 100), catalog=self.catalog)
        first.save([{"label": "划痕", "bbox": [10, 10, 20, 20]}], catalog=self.catalog)
        saved = target.read_bytes()
        with self.assertRaisesRegex(ValueError, "其他程序"):
            second.save([], catalog=self.catalog)
        self.assertEqual(target.read_bytes(), saved)


class YoloDiscoveryAndComparisonTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_yolo_tree_pairs_duplicate_stems_across_splits_and_ignores_classes_txt(self):
        for split in ("train", "test"):
            _save_image(self.root / "images" / split / "dup.bmp", 64, 64)
            lbl = self.root / "labels" / split / "dup.txt"
            lbl.parent.mkdir(parents=True, exist_ok=True)
            lbl.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        unlabeled = _save_image(self.root / "images" / "test" / "new_sample.bmp", 64, 64)
        (self.root / "labels" / "test" / "classes.txt").write_text("掉漆\n划痕\n", encoding="utf-8")
        (self.root / "labels" / "train.cache").write_bytes(b"cache")

        entries = scan_folder(self.root)
        by_image = {entry.image: entry for entry in entries}
        self.assertEqual(len(entries), 3)
        self.assertEqual(
            by_image[(self.root / "images" / "train" / "dup.bmp").resolve()].xml,
            (self.root / "labels" / "train" / "dup.txt").resolve(),
        )
        self.assertEqual(
            by_image[(self.root / "images" / "test" / "dup.bmp").resolve()].xml,
            (self.root / "labels" / "test" / "dup.txt").resolve(),
        )
        self.assertEqual(
            by_image[unlabeled.resolve()].target(),
            (self.root / "labels" / "test" / "new_sample.txt").resolve(),
        )
        self.assertEqual(
            label_dataset_root(self.root / "labels" / "test" / "dup.txt"),
            self.root,
        )

    def test_xml_and_txt_conflict_in_same_folder_is_rejected(self):
        img = _save_image(self.root / "part.png", 64, 64)
        img.with_suffix(".xml").write_text("<DefectDetection><Count>0</Count><Detections/></DefectDetection>")
        img.with_suffix(".txt").write_text("0 0.5 0.5 0.2 0.2\n")
        entry = scan_folder(self.root)[0]
        with self.assertRaisesRegex(ValueError, "同名"):
            AnnotationXml.open(entry, image_size=(64, 64))

    def test_comparison_sources_support_txt_gt_txt_pred_and_mixed_formats(self):
        img_dir = self.root / "images" / "test"
        lbl_dir = self.root / "labels" / "test"
        pred_dir = self.root / "preds"
        for folder in (img_dir, lbl_dir, pred_dir):
            folder.mkdir(parents=True)
        img1 = _save_image(img_dir / "s1.bmp", 100, 100)
        img2 = _save_image(img_dir / "s2.bmp", 100, 100)
        gt1 = lbl_dir / "s1.txt"
        gt1.write_text("0 0.25 0.25 0.20 0.20\n", encoding="utf-8")
        pred1 = pred_dir / "s1.xml"
        pred1.write_text(
            "<DefectDetection><Count>1</Count><Detections><Detection>"
            "<x>15</x><y>15</y><width>20</width><height>20</height><message>掉漆</message>"
            "</Detection></Detections></DefectDetection>",
            encoding="utf-8",
        )
        pred2 = pred_dir / "s2.txt"
        pred2.write_text("1 0.5 0.5 0.2 0.2 0.91\n", encoding="utf-8")

        sources = ComparisonSources(img1, lbl_dir, pred_dir, images=[img1, img2], image_root=img_dir)
        pair1 = sources.resolve(img1)
        pair2 = sources.resolve(img2)
        self.assertEqual((pair1.gt, pair1.prediction), (gt1, pred1))
        # Missing GT in an explicit TXT folder defaults to .txt
        self.assertEqual((pair2.gt, pair2.prediction), (lbl_dir / "s2.txt", pred2))
        self.assertTrue(sources.protects_prediction(pred2))
        self.assertFalse(sources.protects_prediction(gt1))

        # Project config round-trip with bound .txt file
        bound = ComparisonSources(img1, gt1, pred2, images=[img1, img2], image_root=img_dir)
        restored = ComparisonSources.from_config(bound.to_config(), images=[img1, img2])
        self.assertEqual(restored.resolve(img1).gt, gt1)
        self.assertEqual(restored.resolve(img1).prediction, pred2)

        # Metrics scan handles mixed XML/TXT + TXT/missing cleanly
        snapshots = []
        worker = DatasetMetricsScan([img1, img2], sources, min_coverage=0.5)
        worker.result_ready.connect(snapshots.append, Qt.DirectConnection)
        worker.start()
        self.assertTrue(worker.wait(10000))
        self.assertEqual(snapshots[0].errors, {})
        self.assertEqual(dict(snapshots[0].counts), {img1: (1, 1, 1), img2: (0, 0, 1)})


class YoloWorkflowWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(MainWindow, "_get_global_config_path",
                                       return_value=str(self.root / "settings.json")))
        self.enterContext(patch.object(QMessageBox, "question", return_value=QMessageBox.Save))
        for method in ("warning", "information", "critical"):
            self.enterContext(patch.object(QMessageBox, method))
        self.window = MainWindow()
        self.window.show()
        self.window.activateWindow()
        self.app.processEvents()

    def tearDown(self):
        self.window._boxes_dirty = False
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Discard):
            self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_dialog_accepts_txt_sources(self):
        img = _save_image(self.root / "sample.bmp", 64, 64)
        txt = self.root / "sample.txt"
        txt.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        other = self.root / "pred.txt"
        other.write_text("1 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        dialog = ComparisonDialog(txt)
        self.addCleanup(dialog.deleteLater)
        dialog.accept()
        self.assertEqual(dialog.result(), QDialog.Accepted)
        self.assertEqual(dialog.image_path, txt)

        dialog2 = ComparisonDialog(img, gt_source=txt, prediction_source=other)
        self.addCleanup(dialog2.deleteLater)
        dialog2.accept()
        self.assertEqual(dialog2.result(), QDialog.Accepted)
        self.assertEqual((dialog2.gt_source, dialog2.prediction_source), (txt, other))

    def test_open_yolo_tree_single_txt_edit_autosave_export_and_catalog_refresh(self):
        ds = self.root / "dataset_yolo"
        img1 = _save_image(ds / "images" / "test" / "a.bmp", 100, 100, "black")
        img2 = _save_image(ds / "images" / "test" / "b.bmp", 100, 100, "black")
        lbl1 = ds / "labels" / "test" / "a.txt"
        lbl2 = ds / "labels" / "test" / "b.txt"
        lbl1.parent.mkdir(parents=True)
        lbl1.write_text("2 0.250000 0.400000 0.200000 0.200000\n", encoding="utf-8")
        lbl2.write_text("1 0.500000 0.500000 0.300000 0.200000\n", encoding="utf-8")

        # Open directly from a single .txt file inside labels/test
        self.window._open_dataset_path(lbl2)
        self.assertEqual(self.window._current_image_path, str(img2))
        self.assertEqual([b["label"] for b in self.window.canvas.get_annotations()], ["划痕"])

        # Open root dataset folder, edit image 1, navigate with D to autosave to .txt
        self.window._open_dataset_path(ds)
        self.assertEqual(self.window._current_image_path, str(img1))
        self.assertEqual([b["label"] for b in self.window.canvas.get_annotations()], ["污渍"])
        canvas = self.window.canvas
        canvas._pending_rect = QRectF(50, 50, 20, 40)
        canvas._open_label_editor()
        QTest.keyClick(canvas._label_editor, Qt.Key_2)
        self.assertFalse(canvas.has_pending_annotation())
        self.window._on_next_image()
        self.assertEqual(self.window._current_image_path, str(img2))
        self.assertEqual(
            lbl1.read_text(encoding="utf-8").splitlines(),
            [
                "2 0.250000 0.400000 0.200000 0.200000",
                "1 0.600000 0.700000 0.200000 0.400000",
            ],
        )

        # Updating catalog immediately refreshes clean TXT labels on screen
        with patch("app_window.LabelDialog") as dialog:
            dialog.return_value.catalog = LabelCatalog([
                {"name": "掉漆", "aliases": ["1"]},
                {"name": "新划痕", "aliases": ["2"]},
                {"name": "污渍", "aliases": ["3"]},
            ])
            dialog.return_value.exec.side_effect = [True, False]
            self.window._edit_labels()
        self.assertEqual([b["label"] for b in self.window.canvas.get_annotations()], ["新划痕"])

        # Export class crops across unvisited TXT images uses active catalog names
        output = self.root / "export"
        output.mkdir()
        with patch("app_window.ExportDialog") as factory:
            factory.return_value.exec.return_value = QDialog.Accepted
            factory.return_value.options = ExportOptions("class_crops", ("gt",), output, label="新划痕")
            self.window.export_action.trigger()
        deadline = time.monotonic() + 10
        while self.window._export_thread is not None and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertIsNone(self.window._export_thread)
        crops = sorted(output.glob("*.png"))
        self.assertEqual(len(crops), 2)
        self.assertCountEqual([QImage(str(p)).size() for p in crops], [QSize(20, 40), QSize(30, 20)])

    def test_comparison_mode_with_txt_predictions_and_live_recall(self):
        images = self.root / "images"
        gt_dir = self.root / "gt_txt"
        pred_dir = self.root / "pred_txt"
        for folder in (images, gt_dir, pred_dir):
            folder.mkdir()
        img1 = _save_image(images / "图1.bmp", 100, 100)
        _save_image(images / "图2.bmp", 100, 100)
        (gt_dir / "图1.txt").write_text("0 0.25 0.25 0.20 0.20\n", encoding="utf-8")
        pred1 = pred_dir / "图1.txt"
        pred1.write_text("0 0.25 0.25 0.20 0.20 0.95\n", encoding="utf-8")
        pred2 = pred_dir / "图2.txt"
        pred2.write_text("2 0.70 0.70 0.20 0.20 0.80\n", encoding="utf-8")
        pred_before = (pred1.read_bytes(), pred2.read_bytes())

        self.window._open_source(images, img1, comparison_sources=(gt_dir, pred_dir))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if "100.0%" in self.window.dataset_recall.text() and "多检 1" in self.window.dataset_recall.text():
                break
            QTest.qWait(10)
        self.assertIn("100.0%", self.window.dataset_recall.text())
        self.assertIn("正确匹配 1 / 人工标注 1", self.window.dataset_recall.text())
        self.assertIn("多检 1", self.window.dataset_recall.text())
        pred_rects = [item for item in self.window.canvas._prediction_items if isinstance(item, QGraphicsRectItem)]
        self.assertEqual(len(pred_rects), 1)
        self.assertEqual((pred1.read_bytes(), pred2.read_bytes()), pred_before)

        # Save and reopen project retaining TXT comparison sources
        project = str(self.root / "yolo_review.json")
        self.window._save_project_impl(project)
        self.window._on_new_project()
        with patch("app_window.QFileDialog.getOpenFileName", return_value=(project, "")):
            self.window._on_open_project()
        self.assertEqual(self.window._xml_document.path, gt_dir / "图1.txt")
        self.assertEqual(len(self.window.canvas.get_annotations()), 1)
        self.assertEqual(len(self.window._prediction_boxes), 1)

        # Clearing all GT boxes in comparison mode deletes the GT TXT file while preserving read-only predictions.
        self.window.clear_boxes_button.click()
        self.window._on_next_image()
        self.assertFalse((gt_dir / "图1.txt").exists())
        self.assertEqual((pred1.read_bytes(), pred2.read_bytes()), pred_before)
        self.window._on_prev_image()
        self.assertFalse(self.window._annotation_load_error)
        self.assertEqual(self.window.canvas.get_annotations(), [])
        self.assertEqual(len(self.window._prediction_boxes), 1)

    def test_clear_single_bound_gt_file_and_navigate_back_without_error(self):
        images = self.root / "bound_imgs"
        gt_dir = self.root / "bound_gt"
        pred_dir = self.root / "bound_pred"
        for folder in (images, gt_dir, pred_dir):
            folder.mkdir()
        img1 = _save_image(images / "a.bmp", 100, 100)
        _save_image(images / "b.bmp", 100, 100)
        bound_gt = gt_dir / "custom.txt"
        bound_gt.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        pred1 = pred_dir / "a.txt"
        pred1.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        self.window._open_source(images, img1, comparison_sources=(bound_gt, pred_dir))
        self.window.clear_boxes_button.click()
        self.window._on_next_image()
        self.assertFalse(bound_gt.exists())
        self.window._on_prev_image()
        self.assertFalse(self.window._annotation_load_error)
        self.assertTrue(self.window.canvas.isEnabled())
        self.assertEqual(self.window.canvas.get_annotations(), [])
        self.assertEqual(self.window._comparison.source_paths_for(img1), (gt_dir, pred_dir))


if __name__ == "__main__":
    unittest.main()
