"""Discover source images, exported images, and their editable XML/TXT destinations."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtGui import QImageReader


EXPORT_MARKER = ".anomaslice-export"
EXPORT_PNG_KEY = "AnomaSlice-Export"
LABEL_EXTENSIONS = (".xml", ".txt")
TXT_SUBDIRS = ("labels", "txt")
LABEL_SUBDIRS = ("xml", *TXT_SUBDIRS)


def is_label_file(path):
    return Path(path).suffix.casefold() in LABEL_EXTENSIONS


def is_ignored_label_file(path):
    return Path(path).name.casefold() == "classes.txt"


def yolo_mirror_parts(relative_parent):
    """Map an ``images/...`` relative directory to ``labels/...`` using casefolded keys."""
    parts = relative_parent.parts
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].casefold() == "images":
            return tuple(part.casefold() for part in (*parts[:index], "labels", *parts[index + 1:]))
    return None


def yolo_images_parts(relative_parent):
    """Inverse of ``yolo_mirror_parts`` for protection checks inside a YOLO tree."""
    parts = relative_parent.parts
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].casefold() == "labels":
            return (*parts[:index], "images", *parts[index + 1:])
    return None


def label_dataset_root(label_path):
    """Infer the dataset root folder when opening a single XML or YOLO TXT file."""
    path = Path(label_path)
    parent = path.parent
    suffix = path.suffix.casefold()
    if suffix == ".xml" and parent.name.casefold() == "xml":
        return parent.parent
    if suffix == ".txt":
        if parent.name.casefold() in TXT_SUBDIRS:
            return parent.parent
        current = parent
        for _ in range(3):
            upper = current.parent
            if upper == current:
                break
            if current.name.casefold() == "labels":
                try:
                    if any(child.is_dir() and child.name.casefold() == "images" for child in upper.iterdir()):
                        return upper
                except OSError:
                    pass
                break
            current = upper
    return parent


def image_extensions():
    return {bytes(fmt).decode("ascii") for fmt in QImageReader.supportedImageFormats()}


def natural_key(path):
    return [int(s) if i % 2 else s.casefold()
            for i, s in enumerate(re.split(r"([0-9]+)", str(path)))]


@dataclass(frozen=True)
class ImageEntry:
    image: Path
    xml: Path | None = None
    issue: str = ""
    default_target: Path | None = None

    @staticmethod
    def lookup(path, entries):
        image = Path(path).resolve()
        if image not in entries:
            # Older projects store paths only. Index the directory once on demand.
            entries.update((entry.image, entry) for entry in scan_folder(image.parent, recursive=False,
                                                                         selected=image))
        if image not in entries:
            raise ValueError("图片已移动，请重新打开文件夹。")
        return entries[image]

    def target(self):
        if self.issue:
            raise ValueError(self.issue)
        adjacent_xml = self.image.with_suffix(".xml")
        nested_xml = self.image.parent / "xml" / adjacent_xml.name
        adjacent_txt = self.image.with_suffix(".txt")
        nested_labels = self.image.parent / "labels" / adjacent_txt.name
        nested_txt = self.image.parent / "txt" / adjacent_txt.name
        probes = [adjacent_xml, nested_xml, adjacent_txt, nested_labels, nested_txt]
        if self.default_target is not None:
            probes.append(self.default_target)
        matches = set()
        for candidate in probes:
            if candidate.is_file() and not is_ignored_label_file(candidate):
                if not any(existing.samefile(candidate) for existing in matches):
                    matches.add(candidate)
        if self.xml is not None:
            # A case-insensitive Mac volume can open XML/Foo.XML via xml/foo.xml,
            # although those spellings are unequal to pathlib on macOS.
            if self.xml.is_file():
                matches = {p for p in matches if not p.samefile(self.xml)}
            matches.add(self.xml)
        if len(matches) > 1:
            raise ValueError("存在多份同名标签文件，请确认对应文件后重新打开。")
        return next(iter(matches), self.default_target or nested_xml)


def scan_folder(root, *, recursive=True, selected=None):
    root = Path(root).resolve(strict=True)
    formats = image_extensions()
    images = defaultdict(list)
    exports = defaultdict(list)
    labels = defaultdict(list)
    dir_by_rel_key = {}

    def report_error(error):
        raise error

    for directory, subdirs, names in root.walk(on_error=report_error):
        if directory != root and EXPORT_MARKER in names:
            subdirs.clear()
            continue
        rel_key = tuple(part.casefold() for part in directory.relative_to(root).parts)
        dir_by_rel_key.setdefault(rel_key, directory)
        if not recursive:
            subdirs[:] = [d for d in subdirs if directory == root and d.casefold() in LABEL_SUBDIRS]
        for name in names:
            if name.startswith(".anomaslice-write-") and name.endswith(".tmp"):
                continue
            path = directory / name
            ext = path.suffix[1:].lower()
            if ext == "xml" or (ext == "txt" and not is_ignored_label_file(path)):
                labels[path.stem.casefold()].append(path)
            elif (recursive or directory == root) and (ext in formats or QImageReader.imageFormat(str(path))):
                # Both export sequences and patch coordinates can occur in real
                # camera filenames. The embedded marker establishes ownership.
                generated = (ext == "png" and re.search(r"^\d{6,}_|_\d+_\d+$", path.stem)
                             and QImageReader(str(path)).text(EXPORT_PNG_KEY) == "1")
                group = exports if generated else images
                group[path.stem.casefold()].append(path)

    if not images:
        images = exports
    elif selected is not None:
        selected = Path(selected).resolve()
        matching_exports = exports.get(selected.stem.casefold(), ())
        if selected in matching_exports or (is_label_file(selected) and matching_exports
                                            and selected.stem.casefold() not in images):
            images = exports

    matched_formats = defaultdict(set)
    matched_txt_dirs = defaultdict(set)
    pending_unmatched = []
    entries = []
    for stem, group in images.items():
        candidates = labels.get(stem, [])
        nearby = {}
        for image in group:
            mirror_key = yolo_mirror_parts(image.parent.relative_to(root))
            nearby[image] = [
                label for label in candidates
                if label.parent == image.parent
                or (label.suffix.casefold() == ".xml" and label.parent.name.casefold() == "xml"
                    and label.parent.parent == image.parent)
                or (label.suffix.casefold() == ".txt" and label.parent.name.casefold() in TXT_SUBDIRS
                    and label.parent.parent == image.parent)
                or (mirror_key is not None and label.suffix.casefold() == ".txt"
                    and tuple(part.casefold() for part in label.parent.relative_to(root).parts) == mirror_key)
            ]
        owners = Counter(label for matches in nearby.values() for label in matches)
        per_directory = Counter(image.parent for image in group)
        for image, matches in nearby.items():
            if len(matches) == 1 and owners[matches[0]] == 1:
                chosen = matches[0]
                matched_formats[image.parent].add(chosen.suffix.casefold())
                if chosen.suffix.casefold() == ".txt":
                    matched_txt_dirs[image.parent].add(chosen.parent)
                entries.append(ImageEntry(image, chosen))
            elif len(group) == len(candidates) == 1:
                chosen = candidates[0]
                matched_formats[image.parent].add(chosen.suffix.casefold())
                if chosen.suffix.casefold() == ".txt":
                    matched_txt_dirs[image.parent].add(chosen.parent)
                # A unique stem also works for separate image and annotation trees.
                entries.append(ImageEntry(image, chosen))
            elif matches or per_directory[image.parent] > 1 or any(label not in owners for label in candidates):
                entries.append(ImageEntry(image, issue="同名图片或标签有多份，无法确定对应关系。"))
            else:
                pending_unmatched.append(image)

    for image in pending_unmatched:
        default_target = None
        rel_parent = image.parent.relative_to(root)
        mirror_key = yolo_mirror_parts(rel_parent)
        xml_subdir_key = (*tuple(part.casefold() for part in rel_parent.parts), "xml")
        if mirror_key is not None and mirror_key in dir_by_rel_key and xml_subdir_key not in dir_by_rel_key:
            default_target = dir_by_rel_key[mirror_key] / f"{image.stem}.txt"
        elif matched_formats[image.parent] == {".txt"} and xml_subdir_key not in dir_by_rel_key:
            txt_dirs = matched_txt_dirs[image.parent]
            if len(txt_dirs) == 1:
                default_target = next(iter(txt_dirs)) / f"{image.stem}.txt"
        entries.append(ImageEntry(image, default_target=default_target))

    return sorted(entries, key=lambda entry: natural_key(entry.image.relative_to(root)))
