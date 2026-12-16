"""Bind GT and read-only prediction XML/TXT sources to images or a directory tree."""

from collections import defaultdict
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path

from image_dataset import (
    LABEL_SUBDIRS,
    TXT_SUBDIRS,
    is_ignored_label_file,
    is_label_file,
    yolo_images_parts,
)


def same_xml_path(first, second):
    """Compare destinations even if missing, symlinked, or hard-linked."""
    first, second = Path(first), Path(second)
    if first.resolve() == second.resolve():
        return True
    try:
        return first.samefile(second)
    except FileNotFoundError:
        return False


def _file_id(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino


@dataclass(frozen=True)
class XmlPair:
    gt: Path
    prediction: Path


@dataclass(frozen=True)
class _DirectoryContents:
    by_stem: dict
    subdirs: dict
    has_xml: bool
    has_txt: bool


def _read_directory(directory):
    by_stem = defaultdict(list)
    subdirs = defaultdict(list)
    has_xml = has_txt = False
    for path in directory.iterdir():
        name = path.name.casefold()
        if name in LABEL_SUBDIRS and path.is_dir():
            subdirs[name].append(path)
        elif not path.is_dir():
            if name.endswith(".xml"):
                has_xml = True
                by_stem[path.stem.casefold()].append(path)
            elif name.endswith(".txt") and not is_ignored_label_file(path):
                has_txt = True
                by_stem[path.stem.casefold()].append(path)
    return _DirectoryContents(
        {stem: tuple(paths) for stem, paths in by_stem.items()},
        {folder: tuple(paths) for folder, paths in subdirs.items()},
        has_xml,
        has_txt,
    )


def _fresh_lookup():
    return _read_directory


def _scan_lookup():
    return cache(_read_directory)


def _one_match(matches):
    if len(matches) > 1:
        raise ValueError(f"{matches[0].stem} 有多份同名标签文件，请明确选择对应文件。")
    return matches[0]


@dataclass(frozen=True)
class _Source:
    directory: Path
    bound_file: Path | None = None

    @classmethod
    def from_path(cls, path):
        if not path:
            return None
        path = Path(path).absolute()
        if path.is_dir():
            return cls(path)
        if is_label_file(path) and path.is_file():
            return cls(path.parent, path)
        raise ValueError(f"请选择已有的 XML 或 TXT 标签文件或目录：{path}")

    def to_config(self):
        if self.bound_file:
            return {"file": str(self.bound_file)}
        return {"directory": str(self.directory)}


def _config_path(value):
    if not isinstance(value, str) or not value.strip() or not Path(value).is_absolute():
        raise ValueError("工程中的对照来源需要完整的绝对路径。")
    return Path(value)


def _restore_source(value):
    if value is None:
        return None
    if isinstance(value, dict) and set(value) == {"file"}:
        path = _config_path(value["file"])
        if path.is_file() and is_label_file(path):
            return path
    elif isinstance(value, dict) and set(value) == {"directory"}:
        path = _config_path(value["directory"])
        if path.is_dir():
            return path
    raise ValueError("工程中的对照标签来源无效或已移动，请重新选择文件或目录。")


def _yolo_mirror_directory(image, image_root):
    if image_root is None:
        return None
    try:
        relative_parent = image.parent.relative_to(image_root)
    except ValueError:
        return None
    parts = relative_parent.parts
    mirror = None
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].casefold() == "images":
            mirror = (*parts[:index], "labels", *parts[index + 1:])
            break
    if mirror is None:
        return None
    direct = image_root.joinpath(*mirror)
    if direct.is_dir():
        return direct
    # Support case-variant directory names (e.g. Labels/Test) on case-sensitive volumes.
    current = image_root
    for part in mirror:
        candidate = current / part
        if candidate.is_dir():
            current = candidate
            continue
        try:
            matches = [child for child in current.iterdir()
                       if child.is_dir() and child.name.casefold() == part.casefold()]
        except OSError:
            return None
        if len(matches) != 1:
            return None
        current = matches[0]
    return current


class ComparisonSources:
    def __init__(self, selected_image, gt_source=None, prediction_source=None, *, images, image_root=None):
        self.selected_image = Path(selected_image).resolve()
        self._gt = _Source.from_path(gt_source)
        self._prediction = _Source.from_path(prediction_source)
        if self._gt is None and self._prediction is None:
            raise ValueError("请至少指定一个标签文件或目录，以区分可编辑标签和只读对照标签。")
        self._images = {Path(image).resolve() for image in images}
        if self.selected_image not in self._images:
            raise ValueError("最初绑定标签的图片不在当前图片列表中。")
        self.image_root = Path(image_root).resolve(strict=True) if image_root is not None else None
        if self.image_root and (not self.image_root.is_dir() or
                                any(not img.is_relative_to(self.image_root) for img in self._images)):
            raise ValueError("对照图片必须位于所选图片目录中。")
        self._by_stem = defaultdict(list)
        self._by_location = defaultdict(list)
        self._stems_in_dir = defaultdict(set)
        self._deleted_bound_gt = False
        for img in self._images:
            stem = img.stem.casefold()
            self._by_stem[stem].append(img)
            self._by_location[img.parent, stem].append(img)
            self._stems_in_dir[img.parent].add(stem)

    def source_paths_for(self, image):
        image = Path(image).resolve()
        if image not in self._images:
            raise ValueError("图片不在当前对照列表中。")

        def source_path(source):
            if source is None:
                return None
            if (source.bound_file and image == self.selected_image
                    and not (source is self._gt and self._deleted_bound_gt)):
                return source.bound_file
            return source.directory

        return source_path(self._gt), source_path(self._prediction)

    def to_config(self):
        config = {
            "selected_image": str(self.selected_image),
            "gt": self._gt.to_config() if self._gt else None,
            "prediction": self._prediction.to_config() if self._prediction else None,
        }
        if self.image_root is not None:
            config["image_root"] = str(self.image_root)
        return config

    @classmethod
    def from_config(cls, config, *, images):
        required = {"selected_image", "gt", "prediction"}
        if not isinstance(config, dict) or set(config) not in (required, required | {"image_root"}):
            raise ValueError("工程中的标签对照配置不完整。")
        selected = _config_path(config["selected_image"])
        root = _config_path(config["image_root"]) if "image_root" in config else None
        return cls(selected, _restore_source(config["gt"]),
                   _restore_source(config["prediction"]), images=images, image_root=root)

    def resolve(self, image):
        """Resolve fresh on navigation and before writing. Missing layers have a path."""
        return self._resolve(image, _fresh_lookup())

    def scan_resolver(self):
        """Return a resolver with directory-name indexes local to one read-only scan."""
        return partial(self._resolve, lookup=_scan_lookup())

    def export_resolver(self, layers):
        """Read the requested sources. Explicit single layers have independent matching."""
        layers = tuple(layers)
        if not layers or set(layers) - {"gt", "prediction"}:
            raise ValueError("请选择要导出的标签来源。")
        lookup = _scan_lookup()
        sources = {"gt": self._gt, "prediction": self._prediction}
        if len(layers) == 1 and sources[layers[0]] is not None:
            return partial(self._read_explicit_layer, layer=layers[0], source=sources[layers[0]],
                           lookup=lookup)

        def resolve(image):
            pair = self._resolve(image, lookup)
            return {layer: getattr(pair, layer) for layer in layers}

        return resolve

    def _read_explicit_layer(self, image, *, layer, source, lookup):
        image = self._checked_image(image)
        path = self._explicit_path(source, image, lookup)
        self._check_file_binding(image, (path,))
        return {layer: path}

    def mark_gt_deleted(self, path):
        if self._gt and self._gt.bound_file and same_xml_path(path, self._gt.bound_file):
            self._deleted_bound_gt = True

    def mark_gt_saved(self, path):
        if self._gt and self._gt.bound_file and same_xml_path(path, self._gt.bound_file):
            self._deleted_bound_gt = False

    def _explicit_path(self, source, image, lookup):
        path = _one_match(self._explicit_candidates(source, image, lookup))
        if (source is self._gt and image == self.selected_image and source.bound_file
                and not path.is_file() and not self._deleted_bound_gt):
            raise ValueError(f"指定的可编辑标签文件已移动，请重新选择：{path}")
        return path

    def _check_file_binding(self, image, paths):
        if image == self.selected_image:
            return
        for source in (self._gt, self._prediction):
            if source and source.bound_file and any(same_xml_path(p, source.bound_file) for p in paths):
                raise ValueError(f"{source.bound_file.name} 已绑定到 {self.selected_image.name}。")

    @staticmethod
    def _default_suffix(source, directory, lookup):
        if source.bound_file is not None:
            return source.bound_file.suffix.lower()
        try:
            contents = lookup(directory)
        except FileNotFoundError:
            contents = None
        if contents is not None:
            if contents.has_txt and not contents.has_xml:
                return ".txt"
            if contents.has_xml:
                return ".xml"
        if directory != source.directory:
            root_contents = lookup(source.directory)
            if root_contents.has_txt and not root_contents.has_xml:
                return ".txt"
        return ".xml"

    def _explicit_candidates(self, source, image, lookup, *, protect=False):
        if source.bound_file and image == self.selected_image:
            return [source.bound_file]
        stem = image.stem
        stem_key = stem.casefold()
        relative_parent = image.parent.relative_to(self.image_root) if self.image_root else Path()
        mirror_dir = source.directory / relative_parent
        if mirror_dir == source.directory:
            matches = lookup(source.directory).by_stem.get(stem_key, ())
            if matches:
                return list(matches)
            if protect:
                return [source.directory / f"{stem}.xml", source.directory / f"{stem}.txt"]
            suffix = self._default_suffix(source, source.directory, lookup)
            return [source.directory / f"{stem}{suffix}"]
        try:
            matches = lookup(mirror_dir).by_stem.get(stem_key, ())
        except FileNotFoundError:
            matches = ()
        if matches:
            return list(matches)
        flat = lookup(source.directory).by_stem.get(stem_key, ())
        suffix = self._default_suffix(source, mirror_dir, lookup)
        mirror = mirror_dir / f"{stem}{suffix}"
        if not flat:
            if protect:
                protected = [mirror_dir / f"{stem}.xml", mirror_dir / f"{stem}.txt"]
                if not self._by_location.get((self.image_root, stem_key)):
                    # Saving a previously missing flat file could make it a prediction.
                    protected.extend([source.directory / f"{stem}.xml", source.directory / f"{stem}.txt"])
                return protected
            return [mirror]
        if len(self._by_stem[stem_key]) == 1:
            return list(flat)
        if self._by_location.get((self.image_root, stem_key)):
            # The flat label is the exact mirrored location of a root-level image.
            if protect:
                return [mirror_dir / f"{stem}.xml", mirror_dir / f"{stem}.txt"]
            return [mirror]
        if protect:
            return list(flat) + [mirror_dir / f"{stem}.xml", mirror_dir / f"{stem}.txt"]
        raise ValueError(f"{stem} 对应多张同名图片，请按图片相对目录存放标签文件。")

    def _nearby_matches(self, image, lookup):
        root = image.parent
        stem = image.stem
        stem_key = stem.casefold()
        image_stems = self._stems_in_dir.get(root, ())
        contents = lookup(root)
        candidates = list(contents.by_stem.get(stem_key, ()))
        xml_folders = contents.subdirs.get("xml", ())
        if len(xml_folders) > 1:
            raise ValueError("图片旁有多个名为 xml 的目录，请明确选择对应目录。")
        txt_subdir_dirs = {}
        for folder_name in LABEL_SUBDIRS:
            folders = contents.subdirs.get(folder_name, ())
            if len(folders) > 1:
                raise ValueError(f"图片旁有多个名为 {folder_name} 的目录，请明确选择对应目录。")
            if folders:
                folder_contents = lookup(folders[0])
                expected_ext = ".xml" if folder_name == "xml" else ".txt"
                candidates.extend(
                    p for p in folder_contents.by_stem.get(stem_key, ())
                    if p.suffix.casefold() == expected_ext
                )
                if folder_name in TXT_SUBDIRS:
                    txt_subdir_dirs[folder_name] = (folders[0], folder_contents)
        mirror_dir = _yolo_mirror_directory(image, self.image_root)
        if mirror_dir is not None:
            mirror_contents = lookup(mirror_dir)
            candidates.extend(
                p for p in mirror_contents.by_stem.get(stem_key, ())
                if p.suffix.casefold() == ".txt"
            )

        def has_matched_txt(dir_contents):
            return any(
                p.suffix.casefold() == ".txt"
                for matched_stem in image_stems
                for p in dir_contents.by_stem.get(matched_stem, ())
            )

        if xml_folders:
            fallback = xml_folders[0] / f"{stem}.xml"
        elif mirror_dir is not None and not contents.has_xml:
            fallback = mirror_dir / f"{stem}.txt"
        elif "labels" in txt_subdir_dirs and not contents.has_xml and has_matched_txt(txt_subdir_dirs["labels"][1]):
            fallback = txt_subdir_dirs["labels"][0] / f"{stem}.txt"
        elif "txt" in txt_subdir_dirs and not contents.has_xml and has_matched_txt(txt_subdir_dirs["txt"][1]):
            fallback = txt_subdir_dirs["txt"][0] / f"{stem}.txt"
        elif not contents.has_xml and has_matched_txt(contents):
            fallback = root / f"{stem}.txt"
        else:
            fallback = root / "xml" / f"{stem}.xml"
        return candidates, fallback

    def _nearby_candidates(self, image, explicit, lookup):
        # Prefer xml/ when creating a new GT, as in single-source mode.
        candidates, fallback = self._nearby_matches(image, lookup)
        if explicit is not None:
            candidates = [p for p in candidates if not same_xml_path(p, explicit)]
            if same_xml_path(fallback, explicit):
                if fallback.parent == image.parent:
                    subdir = "xml" if fallback.suffix.casefold() == ".xml" else "labels"
                    fallback = image.parent / subdir / fallback.name
                else:
                    fallback = image.parent / fallback.name
        return candidates or [fallback]

    def _nearby_protected_paths(self, image, lookup):
        stem = image.stem
        nearby, fallback = self._nearby_matches(image, lookup)
        possible = set(nearby) | {
            image.with_suffix(".xml"),
            image.with_suffix(".txt"),
            image.parent / "xml" / f"{stem}.xml",
            image.parent / "labels" / f"{stem}.txt",
            image.parent / "txt" / f"{stem}.txt",
            fallback,
        }
        mirror_dir = _yolo_mirror_directory(image, self.image_root)
        if mirror_dir is not None:
            possible.add(mirror_dir / f"{stem}.txt")
        return possible

    def _prediction_candidates(self, image, lookup):
        if self._prediction:
            return self._explicit_candidates(self._prediction, image, lookup, protect=True)
        try:
            gt_candidates = self._explicit_candidates(self._gt, image, lookup)
        except ValueError:
            # Ambiguous GT ownership cannot safely rule out a prediction.
            gt_candidates = ()
        possible = self._nearby_protected_paths(image, lookup)
        if len(gt_candidates) == 1:
            possible = {p for p in possible if not same_xml_path(p, gt_candidates[0])}
        return possible

    def _possible_prediction_owners(self, path):
        """Identify flat, mirrored and adjacent owners from the label location."""
        owners = set()
        for candidate in {path, path.resolve()}:
            stem = candidate.stem.casefold()
            parent = candidate.parent
            if self._prediction:
                for directory in {self._prediction.directory, self._prediction.directory.resolve()}:
                    if parent == directory:
                        owners.update(self._by_stem.get(stem, ()))
                    elif self.image_root and parent.is_relative_to(directory):
                        relative_parent = self.image_root / parent.relative_to(directory)
                        owners.update(self._by_location.get((relative_parent, stem), ()))
            else:
                owners.update(self._by_location.get((parent, stem), ()))
                if parent.name.casefold() in LABEL_SUBDIRS:
                    owners.update(self._by_location.get((parent.parent, stem), ()))
                if self.image_root and parent.is_relative_to(self.image_root):
                    image_parts = yolo_images_parts(parent.relative_to(self.image_root))
                    if image_parts is not None:
                        mirrored_dir = self.image_root.joinpath(*image_parts)
                        owners.update(self._by_location.get((mirrored_dir, stem), ()))
        return owners

    def _prediction_paths(self, images, lookup):
        for image in images:
            yield from self._prediction_candidates(image, lookup)

    def first_protected_target(self, paths):
        """Return the first ordinary GT destination that would write to a prediction."""
        names, file_ids = set(), set()
        for pred in self._prediction_paths(self._images, _scan_lookup()):
            resolved = pred.resolve()
            if resolved not in names:
                names.add(resolved)
                identity = _file_id(resolved)
                if identity is not None:
                    file_ids.add(identity)
        for target in paths:
            target = Path(target)
            resolved = target.resolve()
            if resolved in names or _file_id(resolved) in file_ids:
                return target
        return None

    def protects_prediction(self, path):
        """Check a pending save against predictions for the entire incoming dataset."""
        path = Path(path).absolute()
        if self._prediction and self._prediction.bound_file and same_xml_path(path, self._prediction.bound_file):
            return True
        lookup = _scan_lookup()
        candidates = self._possible_prediction_owners(path)

        def matches(images):
            return any(same_xml_path(path, pred) for pred in self._prediction_paths(images, lookup))

        if matches(candidates):
            return True
        # A prediction may be a symlink (even a dangling one) or a differently
        # named hard link to the pending GT. Only a source switch with dirty
        # edits requires this exhaustive alias check.
        return matches(self._images.difference(candidates))

    def _checked_image(self, image):
        image = Path(image).resolve()
        if image not in self._images:
            raise ValueError("图片不在当前对照列表中。")
        stem = image.stem.casefold()
        if len(self._by_location[image.parent, stem]) > 1 or (not self.image_root and len(self._by_stem[stem]) > 1):
            raise ValueError(f"{image.stem} 有多张同名图片，无法确定对应标签。")
        return image

    def _resolve(self, image, lookup):
        image = self._checked_image(image)
        gt = self._explicit_path(self._gt, image, lookup) if self._gt else None
        prediction = self._explicit_path(self._prediction, image, lookup) if self._prediction else None
        if gt is None:
            gt = _one_match(self._nearby_candidates(image, prediction, lookup))
        if prediction is None:
            prediction = _one_match(self._nearby_candidates(image, gt, lookup))
        if same_xml_path(gt, prediction):
            raise ValueError("可编辑标签与只读对照标签指向同一个文件。请选择不同的文件或目录。")
        self._check_file_binding(image, (gt, prediction))
        # Overlapping source trees and custom file names can make one image's
        # GT point to another image's prediction, even with identical stems.
        for other in self._possible_prediction_owners(gt) - {image}:
            if self._prediction:
                candidates = self._explicit_candidates(self._prediction, other, lookup, protect=True)
            else:
                candidates = self._nearby_protected_paths(other, lookup)
            if any(same_xml_path(gt, p) for p in candidates):
                raise ValueError(f"{gt.name} 与另一张图片的只读对照标签冲突。")
        return XmlPair(gt, prediction)
