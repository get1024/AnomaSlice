"""Read and edit YOLO TXT annotations while preserving untouched lines and confidence."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import re

from PySide6.QtGui import QImage, QImageReader

from xml_annotations import AnnotationXml, delete_annotation_file, write_annotation_bytes, xml_io_lock


_INT_TOKEN = re.compile(r"\d+")
_YAML_KEY_LINE = re.compile(r"^(\s*)names\s*:(.*)$")
_YAML_MAPPING_LINE = re.compile(r"^['\"]?(\d+)['\"]?\s*:\s*(.+)$")
_YAML_METADATA_NAMES = ("dataset.yaml", "data.yaml", "dataset.yml", "data.yml")
_NORM_TOLERANCE = 1e-3


def _strip_yaml_comment(text):
    quote = None
    escaped = False
    for index, ch in enumerate(text):
        if quote == '"':
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quote = None
        elif quote == "'":
            if ch == "'":
                quote = None
        else:
            if ch in ('"', "'"):
                quote = ch
            elif ch == "#" and (index == 0 or text[index - 1].isspace()):
                return text[:index].rstrip()
    return text.rstrip()


def _unquote_yaml_scalar(text):
    value = text.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        if value[0] == "'":
            return value[1:-1].replace("''", "'").strip()
        inner = value[1:-1]
        return re.sub(r'\\(["\\])', r"\1", inner).strip()
    return value


def _split_yaml_flow(text):
    items = []
    current = []
    quote = None
    escaped = False
    for ch in text:
        if quote == '"':
            current.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quote = None
        elif quote == "'":
            current.append(ch)
            if ch == "'":
                quote = None
        else:
            if ch in ('"', "'"):
                quote = ch
                current.append(ch)
            elif ch == ",":
                items.append("".join(current).strip())
                current = []
            else:
                current.append(ch)
    tail = "".join(current).strip()
    if tail:
        items.append(tail)
    return items


def _parse_yaml_names(text):
    lines = text.splitlines()
    for index, raw in enumerate(lines):
        match = _YAML_KEY_LINE.match(raw)
        if not match:
            continue
        base_indent = len(match.group(1).expandtabs(2))
        inline = _strip_yaml_comment(match.group(2)).strip()
        if inline:
            if inline.startswith("[") and inline.endswith("]"):
                result = {}
                for cid, token in enumerate(_split_yaml_flow(inline[1:-1])):
                    name = _unquote_yaml_scalar(token)
                    if name:
                        result[cid] = name
                return result
            if inline.startswith("{") and inline.endswith("}"):
                result = {}
                for item in _split_yaml_flow(inline[1:-1]):
                    if ":" not in item:
                        return {}
                    key, val = item.split(":", 1)
                    key = _unquote_yaml_scalar(key)
                    val = _unquote_yaml_scalar(val)
                    if not _INT_TOKEN.fullmatch(key) or not val:
                        return {}
                    result[int(key)] = val
                return result
            return {}

        result = {}
        seq_index = 0
        for follow in lines[index + 1:]:
            cleaned = _strip_yaml_comment(follow)
            if not cleaned.strip():
                continue
            indent = len(cleaned.expandtabs(2)) - len(cleaned.expandtabs(2).lstrip(" "))
            if indent <= base_indent:
                break
            stripped = cleaned.strip()
            if stripped.startswith("- "):
                name = _unquote_yaml_scalar(stripped[2:])
                if name:
                    result[seq_index] = name
                seq_index += 1
            else:
                entry = _YAML_MAPPING_LINE.match(stripped)
                if not entry:
                    break
                name = _unquote_yaml_scalar(entry.group(2))
                if name:
                    result[int(entry.group(1))] = name
        if result:
            return result
    return {}


def _metadata_directories(label_path):
    start = Path(label_path).parent
    directories = [start]
    current = start
    for _ in range(4):
        parent = current.parent
        if parent == current:
            break
        if current.name.casefold() in ("labels", "txt"):
            if current not in directories:
                directories.append(current)
            if parent not in directories:
                directories.append(parent)
            break
        current = parent
    return directories


def load_yolo_class_names(label_path):
    """Discover optional YOLO class names from nearby classes.txt or dataset/data YAML."""
    for directory in _metadata_directories(label_path):
        classes_file = directory / "classes.txt"
        try:
            if classes_file.is_file():
                lines = classes_file.read_text(encoding="utf-8-sig").splitlines()
                while lines and not lines[-1].strip():
                    lines.pop()
                names = {i: line.strip() for i, line in enumerate(lines) if line.strip()}
                if names:
                    return names
        except (OSError, UnicodeError):
            pass
        for filename in _YAML_METADATA_NAMES:
            yaml_file = directory / filename
            try:
                if yaml_file.is_file():
                    names = _parse_yaml_names(yaml_file.read_text(encoding="utf-8-sig"))
                    if names:
                        return names
            except (OSError, UnicodeError):
                pass
    return {}


def read_image_size(image_path):
    """Read image (width, height) via header metadata first, falling back to full decode."""
    path = str(image_path)
    size = QImageReader(path).size()
    if size.isValid() and size.width() > 0 and size.height() > 0:
        return size.width(), size.height()
    image = QImage(path)
    if not image.isNull() and image.width() > 0 and image.height() > 0:
        return image.width(), image.height()
    raise ValueError(f"无法读取图片尺寸以解析 TXT 标签：{Path(image_path).name}")


def _resolve_read_label(class_id, class_names, catalog):
    if class_id in class_names:
        raw = class_names[class_id]
        if catalog is not None:
            resolved = catalog.resolve(raw)
            collisions = sum(1 for name in class_names.values() if catalog.resolve(name) == resolved)
            if collisions == 1:
                return resolved
        return raw
    if catalog is not None:
        records = catalog.to_list()
        if 0 <= class_id < len(records):
            return records[class_id]["name"]
    return str(class_id)


def _resolve_write_class_id(label, class_names, catalog):
    if not isinstance(label, str) or not label.strip():
        raise ValueError("标签不能为空")
    text = label.strip()
    exact = [cid for cid, name in class_names.items() if name == text]
    if len(exact) == 1:
        return exact[0]
    if catalog is not None and class_names:
        mapped = [cid for cid, name in class_names.items() if catalog.resolve(name) == text]
        if len(mapped) == 1:
            return mapped[0]
    if catalog is not None:
        for index, record in enumerate(catalog.to_list()):
            if record["name"] == text:
                return index
    if _INT_TOKEN.fullmatch(text):
        return int(text)
    if catalog is not None:
        resolved = catalog.resolve(text)
        if resolved != text:
            exact = [cid for cid, name in class_names.items() if name == resolved]
            if len(exact) == 1:
                return exact[0]
            if class_names:
                mapped = [cid for cid, name in class_names.items() if catalog.resolve(name) == resolved]
                if len(mapped) == 1:
                    return mapped[0]
            for index, record in enumerate(catalog.to_list()):
                if record["name"] == resolved:
                    return index
    raise ValueError(
        f"YOLO TXT 标签仅支持整数类别编号，无法将“{text}”映射为编号。"
        "请在“缺陷种类与别名”中添加该类别，或输入非负整数编号。"
    )


class AnnotationTxt:
    """Read and edit YOLO TXT labels (``class cx cy w h [conf]``) losslessly."""

    def __init__(self, path, source, *, image_size=None, image_path=None, catalog=None, class_names=None):
        self.path = Path(path)
        self._source = source
        self._newline = "\r\n" if b"\r\n" in (source or b"") else "\n"
        self._bom = (source or b"").startswith(b"\xef\xbb\xbf")
        self._image_size = image_size
        self._image_path = Path(image_path) if image_path is not None else None
        self._catalog = catalog
        self._class_names = dict(class_names) if class_names is not None else load_yolo_class_names(self.path)
        self._original_lines = []
        self._original = []

        if source is not None:
            try:
                text = source.decode("utf-8-sig")
            except UnicodeDecodeError as error:
                raise ValueError(f"TXT 标签编码无效，需要 UTF-8 文本：{error}") from error
            entries = [(line_no, raw.strip()) for line_no, raw in enumerate(text.splitlines(), 1) if raw.strip()]
            if entries:
                img_w, img_h = self._require_image_size()
                for index, (line_no, stripped) in enumerate(entries):
                    parts = stripped.split()
                    if len(parts) not in (5, 6):
                        raise ValueError(
                            f"TXT 第 {line_no} 行格式无效，需要 5 列（类别 cx cy w h）或 6 列（含置信度）"
                        )
                    if not _INT_TOKEN.fullmatch(parts[0]):
                        raise ValueError(f"TXT 第 {line_no} 行的类别编号无效：{parts[0]}")
                    class_id = int(parts[0])
                    try:
                        cx, cy, bw, bh = (float(token) for token in parts[1:5])
                    except ValueError as error:
                        raise ValueError(f"TXT 第 {line_no} 行的坐标或尺寸无效") from error
                    if (
                        not all(map(math.isfinite, (cx, cy, bw, bh)))
                        or bw <= 0 or bh <= 0
                        or not (-_NORM_TOLERANCE <= cx <= 1 + _NORM_TOLERANCE)
                        or not (-_NORM_TOLERANCE <= cy <= 1 + _NORM_TOLERANCE)
                        or bw > 1 + _NORM_TOLERANCE or bh > 1 + _NORM_TOLERANCE
                    ):
                        raise ValueError(f"TXT 第 {line_no} 行的归一化坐标或尺寸无效")
                    conf = ""
                    conf_token = None
                    if len(parts) == 6:
                        try:
                            conf_val = float(parts[5])
                            if not math.isfinite(conf_val):
                                raise ValueError
                        except ValueError as error:
                            raise ValueError(f"TXT 第 {line_no} 行的置信度无效：{parts[5]}") from error
                        conf = parts[5]
                        conf_token = parts[5]
                    pw = round(bw * img_w, 6)
                    ph = round(bh * img_h, 6)
                    px = round((cx - bw / 2.0) * img_w, 6)
                    py = round((cy - bh / 2.0) * img_h, 6)
                    if pw <= 0 or ph <= 0:
                        raise ValueError(f"TXT 第 {line_no} 行的框尺寸过小")
                    label = _resolve_read_label(class_id, self._class_names, self._catalog)
                    self._original_lines.append((stripped, class_id, tuple(parts[1:5]), conf_token))
                    self._original.append({
                        "source_id": index,
                        "bbox": [px, py, pw, ph],
                        "label": label,
                        "color": "",
                        "confidence": conf,
                    })
        self.boxes = deepcopy(self._original)

    def _require_image_size(self):
        if self._image_size is None and self._image_path is not None:
            self._image_size = read_image_size(self._image_path)
        size = self._image_size
        if (
            not isinstance(size, (tuple, list)) or len(size) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in size)
        ):
            raise ValueError("读取或保存 YOLO TXT 标签需要有效的图片尺寸。")
        return float(size[0]), float(size[1])

    def _format_yolo_bbox(self, bbox):
        img_w, img_h = self._require_image_size()
        try:
            x, y, w, h = (float(v) for v in bbox)
        except (TypeError, ValueError) as error:
            raise ValueError("标注框坐标或尺寸无效") from error
        if not all(map(math.isfinite, (x, y, w, h))) or w <= 0 or h <= 0:
            raise ValueError("标注框坐标或尺寸无效")
        cx = (x + w / 2.0) / img_w
        cy = (y + h / 2.0) / img_h
        bw = w / img_w
        bh = h / img_h
        return f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"

    @classmethod
    def open_path(cls, path, *, must_exist=False, image_size=None, image_path=None, catalog=None, class_names=None):
        path = Path(path)
        try:
            with xml_io_lock:
                source = path.read_bytes()
        except FileNotFoundError:
            if must_exist:
                raise
            source = None
        return cls(
            path,
            source,
            image_size=image_size,
            image_path=image_path,
            catalog=catalog,
            class_names=class_names,
        )

    @property
    def exists(self):
        return self._source is not None

    def save(self, boxes, *, catalog=None):
        if not boxes:
            delete_annotation_file(self.path, self._source, kind="TXT 标签")
            self._source = None
            self.boxes = []
            return
        if self.exists and boxes == self.boxes:
            return
        active_catalog = catalog if catalog is not None else self._catalog
        ids = [box["source_id"] for box in boxes if "source_id" in box]
        if ids != sorted(set(ids)) or any(i < 0 or i >= len(self._original) for i in ids):
            raise ValueError("待保存的框与打开的 TXT 标注行不对应")

        lines = []
        for box in boxes:
            if "source_id" in box:
                index = box["source_id"]
                original = self._original[index]
                raw_line, orig_cid, coord_tokens, conf_token = self._original_lines[index]
                same_label = box["label"] == original["label"]
                same_bbox = box["bbox"] == original["bbox"]
                if same_label and same_bbox:
                    lines.append(raw_line)
                    continue
                class_id = (
                    orig_cid if same_label
                    else _resolve_write_class_id(box["label"], self._class_names, active_catalog)
                )
                coords = coord_tokens if same_bbox else self._format_yolo_bbox(box["bbox"])
                tokens = [str(class_id), *coords]
                if conf_token is not None:
                    tokens.append(conf_token)
                lines.append(" ".join(tokens))
            else:
                class_id = _resolve_write_class_id(box["label"], self._class_names, active_catalog)
                coords = self._format_yolo_bbox(box["bbox"])
                lines.append(" ".join([str(class_id), *coords]))

        encoded = (self._newline.join(lines) + self._newline).encode("utf-8") if lines else b""
        if self._bom:
            encoded = b"\xef\xbb\xbf" + encoded
        write_annotation_bytes(self.path, encoded, self._source, kind="TXT 标签")
        self._source = encoded
        self.boxes = deepcopy(boxes)


def open_annotation_path(path, *, must_exist=False, image_size=None, image_path=None, catalog=None):
    return AnnotationXml.open_path(
        path,
        must_exist=must_exist,
        image_size=image_size,
        image_path=image_path,
        catalog=catalog,
    )


def open_annotation_entry(entry, *, image_size=None, catalog=None):
    return AnnotationXml.open(entry, image_size=image_size, catalog=catalog)


def open_annotation_for_image(entry, width, height, embedded_boxes, *, catalog=None):
    return AnnotationXml.for_image(entry, width, height, embedded_boxes, catalog=catalog)
