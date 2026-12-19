use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use quick_xml::events::{BytesEnd, BytesStart, BytesText, Event};
use quick_xml::{Reader, Writer};

use crate::catalog::{label_color, AnnotationBox, AnnotationStore, LabelCatalog, LegacyIntBox};
use crate::dataset::ImageEntry;
use crate::error::{AnomaError, Result};
use crate::fs_atomic::{delete_annotation_file, write_annotation_bytes, XML_IO_LOCK};
use crate::yolo_annotations::AnnotationTxt;

const EMPTY_TEMPLATE: &str = "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<DefectDetection>\n  <RawCount>0</RawCount>\n  <Count>0</Count>\n  <Detections/>\n</DefectDetection>";

#[derive(Debug, Clone)]
enum XmlNode {
    Decl(String),
    Comment(String),
    Text(String),
    CData(String),
    Element(XmlElement),
}

#[derive(Debug, Clone)]
struct XmlElement {
    name: String,
    attrs: Vec<(String, String)>,
    children: Vec<XmlNode>,
    was_empty: bool,
}

impl XmlElement {
    fn child_elements(&self, tag: &str) -> Vec<usize> {
        self.children
            .iter()
            .enumerate()
            .filter_map(|(i, node)| match node {
                XmlNode::Element(el) if el.name == tag => Some(i),
                _ => None,
            })
            .collect()
    }

    fn one_child_index(&self, tag: &str) -> Result<usize> {
        let matches = self.child_elements(tag);
        if matches.len() != 1 {
            return Err(AnomaError::validation(format!(
                "{} 中应有一个 {tag} 节点",
                self.name
            )));
        }
        Ok(matches[0])
    }

    fn one_child(&self, tag: &str) -> Result<&XmlElement> {
        let idx = self.one_child_index(tag)?;
        match &self.children[idx] {
            XmlNode::Element(el) => Ok(el),
            _ => unreachable!(),
        }
    }

    fn one_child_mut(&mut self, tag: &str) -> Result<&mut XmlElement> {
        let idx = self.one_child_index(tag)?;
        match &mut self.children[idx] {
            XmlNode::Element(el) => Ok(el),
            _ => unreachable!(),
        }
    }

    fn child_text(&self, tag: &str) -> String {
        let matches = self.child_elements(tag);
        let Some(&first_idx) = matches.first() else {
            return String::new();
        };
        let XmlNode::Element(el) = &self.children[first_idx] else {
            return String::new();
        };
        let mut out = String::new();
        for child in &el.children {
            match child {
                XmlNode::Text(t) | XmlNode::CData(t) => out.push_str(t),
                _ => {}
            }
        }
        out.trim().to_string()
    }

    fn set_child_text(&mut self, tag: &str, value: &str) {
        let matches = self.child_elements(tag);
        if let Some(&first_idx) = matches.first() {
            if let XmlNode::Element(el) = &mut self.children[first_idx] {
                el.children
                    .retain(|n| !matches!(n, XmlNode::Text(_) | XmlNode::CData(_)));
                if !value.is_empty() {
                    el.children.push(XmlNode::Text(value.to_string()));
                }
                el.was_empty = el.children.is_empty();
            }
        } else {
            let mut children = Vec::new();
            if !value.is_empty() {
                children.push(XmlNode::Text(value.to_string()));
            }
            self.children.push(XmlNode::Element(XmlElement {
                name: tag.to_string(),
                attrs: Vec::new(),
                children,
                was_empty: value.is_empty(),
            }));
            self.was_empty = false;
        }
    }

    fn set_attr(&mut self, key: &str, val: &str) {
        if let Some(pair) = self.attrs.iter_mut().find(|(k, _)| k == key) {
            pair.1 = val.to_string();
        } else {
            self.attrs.push((key.to_string(), val.to_string()));
        }
    }
}

#[derive(Debug, Clone)]
struct XmlDom {
    nodes: Vec<XmlNode>,
}

impl XmlDom {
    fn parse(xml_text: &str) -> Result<Self> {
        let mut reader = Reader::from_str(xml_text);
        reader.config_mut().trim_text(false);
        reader.config_mut().check_end_names = true;

        let mut root_nodes: Vec<XmlNode> = Vec::new();
        let mut stack: Vec<XmlElement> = Vec::new();

        loop {
            match reader.read_event() {
                Ok(Event::Decl(decl)) => {
                    let raw = String::from_utf8_lossy(decl.as_ref()).into_owned();
                    push_node(&mut root_nodes, &mut stack, XmlNode::Decl(raw));
                }
                Ok(Event::Start(start)) => {
                    let el = parse_start_element(&reader, &start, false)?;
                    stack.push(el);
                }
                Ok(Event::Empty(empty)) => {
                    let el = parse_start_element(&reader, &empty, true)?;
                    push_node(&mut root_nodes, &mut stack, XmlNode::Element(el));
                }
                Ok(Event::End(_)) => {
                    let el = stack.pop().ok_or_else(|| {
                        AnomaError::validation("XML 解析失败：闭合标签不匹配")
                    })?;
                    push_node(&mut root_nodes, &mut stack, XmlNode::Element(el));
                }
                Ok(Event::Text(text)) => {
                    let unescaped = text
                        .unescape()
                        .map_err(|e| AnomaError::validation(format!("XML 解析失败：{e}")))?
                        .into_owned();
                    push_node(&mut root_nodes, &mut stack, XmlNode::Text(unescaped));
                }
                Ok(Event::CData(cdata)) => {
                    let raw = String::from_utf8_lossy(cdata.as_ref()).into_owned();
                    push_node(&mut root_nodes, &mut stack, XmlNode::CData(raw));
                }
                Ok(Event::Comment(comment)) => {
                    let raw = String::from_utf8_lossy(comment.as_ref()).into_owned();
                    push_node(&mut root_nodes, &mut stack, XmlNode::Comment(raw));
                }
                Ok(Event::PI(_)) | Ok(Event::DocType(_)) => {}
                Ok(Event::Eof) => break,
                Err(err) => {
                    return Err(AnomaError::validation(format!("XML 解析失败：{err}")));
                }
            }
        }

        if !stack.is_empty() {
            return Err(AnomaError::validation("XML 解析失败：存在未闭合标签"));
        }
        if !root_nodes.iter().any(|n| matches!(n, XmlNode::Element(_))) {
            return Err(AnomaError::validation("XML 解析失败：缺少根节点"));
        }

        Ok(Self { nodes: root_nodes })
    }

    fn root_element(&self) -> Result<&XmlElement> {
        let mut elements = self.nodes.iter().filter_map(|n| match n {
            XmlNode::Element(el) => Some(el),
            _ => None,
        });
        let first = elements
            .next()
            .ok_or_else(|| AnomaError::validation("XML 解析失败：缺少根节点"))?;
        if elements.next().is_some() {
            return Err(AnomaError::validation("XML 解析失败：存在多个根节点"));
        }
        Ok(first)
    }

    fn root_element_mut(&mut self) -> Result<&mut XmlElement> {
        self.nodes
            .iter_mut()
            .find_map(|n| match n {
                XmlNode::Element(el) => Some(el),
                _ => None,
            })
            .ok_or_else(|| AnomaError::validation("XML 解析失败：缺少根节点"))
    }

    fn serialize(&self) -> Result<String> {
        let mut writer = Writer::new(Vec::new());
        let has_decl = self.nodes.iter().any(|n| matches!(n, XmlNode::Decl(_)));
        if !has_decl {
            writer
                .write_event(Event::Text(BytesText::from_escaped(
                    "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n",
                )))
                .map_err(|e| AnomaError::validation(e.to_string()))?;
        }
        for (i, node) in self.nodes.iter().enumerate() {
            write_xml_node(&mut writer, node)?;
            if matches!(node, XmlNode::Decl(_)) {
                let next_starts_with_newline = matches!(
                    self.nodes.get(i + 1),
                    Some(XmlNode::Text(t)) if t.starts_with('\n') || t.starts_with("\r\n")
                );
                if !next_starts_with_newline {
                    writer
                        .write_event(Event::Text(BytesText::new("\n")))
                        .map_err(|e| AnomaError::validation(e.to_string()))?;
                }
            }
        }
        let bytes = writer.into_inner();
        String::from_utf8(bytes).map_err(|e| AnomaError::validation(e.to_string()))
    }
}

fn push_node(root_nodes: &mut Vec<XmlNode>, stack: &mut [XmlElement], node: XmlNode) {
    if let Some(parent) = stack.last_mut() {
        parent.children.push(node);
    } else {
        root_nodes.push(node);
    }
}

fn parse_start_element(
    reader: &Reader<&[u8]>,
    start: &BytesStart<'_>,
    was_empty: bool,
) -> Result<XmlElement> {
    let name = reader
        .decoder()
        .decode(start.name().as_ref())
        .map_err(|e| AnomaError::validation(format!("XML 解析失败：{e}")))?
        .into_owned();
    let mut attrs = Vec::new();
    for attr in start.attributes() {
        let attr = attr.map_err(|e| AnomaError::validation(format!("XML 属性解析失败：{e}")))?;
        let key = reader
            .decoder()
            .decode(attr.key.as_ref())
            .map_err(|e| AnomaError::validation(format!("XML 属性名无效：{e}")))?
            .into_owned();
        let val = attr
            .unescape_value()
            .map_err(|e| AnomaError::validation(format!("XML 属性值无效：{e}")))?
            .into_owned();
        attrs.push((key, val));
    }
    Ok(XmlElement {
        name,
        attrs,
        children: Vec::new(),
        was_empty,
    })
}

fn write_xml_node<W: std::io::Write>(writer: &mut Writer<W>, node: &XmlNode) -> Result<()> {
    match node {
        XmlNode::Decl(raw) => {
            let formatted = format!("<?{raw}?>");
            writer
                .write_event(Event::Text(BytesText::from_escaped(&formatted)))
                .map_err(|e| AnomaError::validation(e.to_string()))?;
        }
        XmlNode::Comment(raw) => {
            writer
                .write_event(Event::Comment(BytesText::from_escaped(raw)))
                .map_err(|e| AnomaError::validation(e.to_string()))?;
        }
        XmlNode::Text(text) => {
            writer
                .write_event(Event::Text(BytesText::new(text)))
                .map_err(|e| AnomaError::validation(e.to_string()))?;
        }
        XmlNode::CData(raw) => {
            let formatted = format!("<![CDATA[{raw}]]>");
            writer
                .write_event(Event::Text(BytesText::from_escaped(&formatted)))
                .map_err(|e| AnomaError::validation(e.to_string()))?;
        }
        XmlNode::Element(el) => {
            let mut start = BytesStart::new(el.name.as_str());
            for (k, v) in &el.attrs {
                start.push_attribute((k.as_str(), v.as_str()));
            }
            if el.children.is_empty() && el.was_empty {
                writer
                    .write_event(Event::Empty(start))
                    .map_err(|e| AnomaError::validation(e.to_string()))?;
            } else {
                writer
                    .write_event(Event::Start(start))
                    .map_err(|e| AnomaError::validation(e.to_string()))?;
                for child in &el.children {
                    write_xml_node(writer, child)?;
                }
                writer
                    .write_event(Event::End(BytesEnd::new(el.name.as_str())))
                    .map_err(|e| AnomaError::validation(e.to_string()))?;
            }
        }
    }
    Ok(())
}

fn format_coord(value: f64) -> String {
    if value.fract() == 0.0 && value >= i64::MIN as f64 && value <= i64::MAX as f64 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    }
}

#[derive(Debug, Clone)]
pub struct AnnotationXml {
    pub path: PathBuf,
    source: Option<Vec<u8>>,
    crlf: bool,
    bom: bool,
    template_dom: XmlDom,
    original: Vec<AnnotationBox>,
    pub boxes: Vec<AnnotationBox>,
}

impl AnnotationXml {
    pub fn from_bytes(path: impl Into<PathBuf>, source: Option<Vec<u8>>) -> Result<Self> {
        let path = path.into();
        let raw_bytes = source.as_deref();
        let crlf = raw_bytes
            .map(|b| b.windows(2).any(|w| w == b"\r\n"))
            .unwrap_or(false);
        let bom = raw_bytes
            .map(|b| b.starts_with(b"\xef\xbb\xbf"))
            .unwrap_or(false);

        let xml_str = match raw_bytes {
            Some(bytes) => {
                let without_bom = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
                std::str::from_utf8(without_bom)
                    .map_err(|e| AnomaError::validation(format!("XML 编码无效：{e}")))?
            }
            None => EMPTY_TEMPLATE,
        };
        let normalized = xml_str.replace("\r\n", "\n");
        let dom = XmlDom::parse(&normalized)?;
        let root = dom.root_element()?;
        if root.name != "DefectDetection" {
            return Err(AnomaError::validation("需要 DefectDetection 格式的缺陷 XML"));
        }
        let _ = root.one_child("Count")?;
        let detections = root.one_child("Detections")?;

        let mut original = Vec::new();
        for (index, child_idx) in detections.child_elements("Detection").into_iter().enumerate() {
            let XmlNode::Element(det) = &detections.children[child_idx] else {
                continue;
            };
            let parse_field = |field: &str| -> Result<f64> {
                let text = det.child_text(field);
                let val: f64 = text.parse().map_err(|_| {
                    AnomaError::validation(format!("第 {} 个框的坐标或尺寸无效", index + 1))
                })?;
                if !val.is_finite() {
                    return Err(AnomaError::validation(format!(
                        "第 {} 个框的坐标或尺寸无效",
                        index + 1
                    )));
                }
                Ok(val)
            };
            let x = parse_field("x")?;
            let y = parse_field("y")?;
            let w = parse_field("width")?;
            let h = parse_field("height")?;
            if w <= 0.0 || h <= 0.0 {
                return Err(AnomaError::validation(format!(
                    "第 {} 个框的坐标或尺寸无效",
                    index + 1
                )));
            }
            let msg = det.child_text("message");
            original.push(AnnotationBox {
                source_id: Some(index),
                label: if msg.is_empty() {
                    "缺陷".to_string()
                } else {
                    msg
                },
                bbox: [x, y, w, h],
                color: det.child_text("color"),
                confidence: det.child_text("confidence"),
            });
        }

        let boxes = original.clone();
        Ok(Self {
            path,
            source,
            crlf,
            bom,
            template_dom: dom,
            original,
            boxes,
        })
    }

    pub fn open_xml_path(path: &Path, must_exist: bool) -> Result<Self> {
        let source = {
            let _guard = XML_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            match fs::read(path) {
                Ok(bytes) => Some(bytes),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    if must_exist {
                        return Err(AnomaError::NotFound(path.to_path_buf()));
                    }
                    None
                }
                Err(err) => return Err(AnomaError::Io(err)),
            }
        };
        Self::from_bytes(path.to_path_buf(), source)
    }

    pub fn exists(&self) -> bool {
        self.source.is_some()
    }

    /// Strict predicate for automatic empty-file deletion (on load or dataset cleanup).
    /// Returns true ONLY when the file is a valid `DefectDetection` document that unambiguously
    /// contains zero boxes: `<Count>` is 0 (or blank), `<Detections>` has zero child elements of
    /// any tag name, and no stray `Detection` node exists under the root element.
    pub fn is_empty_for_auto_cleanup(&self) -> bool {
        if !self.exists() || !self.boxes.is_empty() || !self.original.is_empty() {
            return false;
        }
        let Ok(root) = self.template_dom.root_element() else {
            return false;
        };
        if root.name != "DefectDetection" {
            return false;
        }
        let count_text = root.child_text("Count");
        if !count_text.is_empty() && count_text.parse::<usize>().ok() != Some(0) {
            return false;
        }
        let Ok(detections) = root.one_child("Detections") else {
            return false;
        };
        if detections
            .children
            .iter()
            .any(|node| matches!(node, XmlNode::Element(_)))
        {
            return false;
        }
        !root.children.iter().any(|node| {
            matches!(node, XmlNode::Element(el) if el.name.eq_ignore_ascii_case("detection"))
        })
    }

    pub fn save(&mut self, boxes: &[AnnotationBox]) -> Result<()> {
        if boxes.is_empty() {
            delete_annotation_file(&self.path, self.source.as_deref(), "XML")?;
            self.source = None;
            self.boxes.clear();
            return Ok(());
        }
        if self.exists() && boxes == self.boxes.as_slice() {
            return Ok(());
        }

        // Validate source_id ordering and uniqueness against self.original.
        let mut seen_ids = HashSet::new();
        let mut prev_id: Option<usize> = None;
        for b in boxes {
            if let Some(sid) = b.source_id {
                if sid >= self.original.len()
                    || !seen_ids.insert(sid)
                    || prev_id.is_some_and(|p| sid < p)
                {
                    return Err(AnomaError::validation("待保存的框与打开的 XML 节点不对应"));
                }
                prev_id = Some(sid);
            }
        }

        let kept: HashMap<usize, (usize, &AnnotationBox)> = boxes
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.source_id.map(|sid| (sid, (i + 1, b))))
            .collect();

        let mut dom = self.template_dom.clone();
        {
            let root = dom.root_element_mut()?;
            {
                let detections = root.one_child_mut("Detections")?;
                let det_indices = detections.child_elements("Detection");
                let mut to_remove: Vec<usize> = Vec::new();

                for (det_order, child_pos) in det_indices.into_iter().enumerate() {
                    if let Some(&(ordinal, updated_box)) = kept.get(&det_order) {
                        if let XmlNode::Element(node) = &mut detections.children[child_pos] {
                            node.set_attr("index", &ordinal.to_string());
                            let orig = &self.original[det_order];
                            if updated_box.label != orig.label {
                                node.set_child_text("message", &updated_box.label);
                            }
                            let names = ["x", "y", "width", "height"];
                            for ((&field_name, &new_v), &old_v) in
                                names.iter().zip(&updated_box.bbox).zip(&orig.bbox)
                            {
                                if new_v != old_v {
                                    node.set_child_text(field_name, &format_coord(new_v));
                                }
                            }
                        }
                    } else {
                        if child_pos > 0 {
                            if let XmlNode::Text(ws) = &detections.children[child_pos - 1] {
                                if ws.trim().is_empty() {
                                    to_remove.push(child_pos - 1);
                                }
                            }
                        }
                        to_remove.push(child_pos);
                    }
                }

                to_remove.sort_unstable();
                to_remove.dedup();
                for &idx in to_remove.iter().rev() {
                    detections.children.remove(idx);
                }

                for (i, b) in boxes.iter().enumerate() {
                    if b.source_id.is_some() {
                        continue;
                    }
                    let ordinal = i + 1;
                    if let Some(XmlNode::Text(ws)) = detections.children.last() {
                        if ws.trim().is_empty() {
                            detections.children.pop();
                        }
                    }
                    detections.was_empty = false;
                    detections.children.push(XmlNode::Text("\n    ".to_string()));
                    let mut det_el = XmlElement {
                        name: "Detection".to_string(),
                        attrs: vec![
                            ("index".to_string(), ordinal.to_string()),
                            ("source".to_string(), "manual".to_string()),
                        ],
                        children: Vec::new(),
                        was_empty: false,
                    };
                    let fields = [
                        ("x", format_coord(b.bbox[0])),
                        ("y", format_coord(b.bbox[1])),
                        ("width", format_coord(b.bbox[2])),
                        ("height", format_coord(b.bbox[3])),
                        ("message", b.label.clone()),
                        ("confidence", String::new()),
                        (
                            "color",
                            if b.color.is_empty() {
                                label_color(&b.label)
                            } else {
                                b.color.clone()
                            },
                        ),
                    ];
                    for (fname, fval) in fields {
                        det_el.children.push(XmlNode::Text("\n      ".to_string()));
                        det_el.set_child_text(fname, &fval);
                    }
                    det_el.children.push(XmlNode::Text("\n    ".to_string()));
                    detections.children.push(XmlNode::Element(det_el));
                    detections.children.push(XmlNode::Text("\n  ".to_string()));
                }
            }
            root.set_child_text("Count", &boxes.len().to_string());
        }

        let mut serialized = dom.serialize()?;
        // Verify generated XML is well-formed before touching disk.
        let _ = XmlDom::parse(&serialized)?;
        if self.crlf {
            serialized = serialized.replace('\n', "\r\n");
        }
        let mut encoded = Vec::with_capacity(serialized.len() + 3);
        if self.bom {
            encoded.extend_from_slice(b"\xef\xbb\xbf");
        }
        encoded.extend_from_slice(serialized.as_bytes());

        write_annotation_bytes(&self.path, &encoded, self.source.as_deref(), "XML")?;
        self.source = Some(encoded);
        self.boxes = boxes.to_vec();
        Ok(())
    }
}

/// Unified polymorphism over DefectDetection `.xml` and YOLO `.txt` label documents.
#[derive(Debug, Clone)]
pub enum AnnotationDocument {
    Xml(AnnotationXml),
    Txt(AnnotationTxt),
}

impl AnnotationDocument {
    pub fn open_path(
        path: &Path,
        must_exist: bool,
        image_size: Option<(u64, u64)>,
        image_path: Option<&Path>,
        catalog: Option<&LabelCatalog>,
    ) -> Result<Self> {
        let is_txt = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"));
        if is_txt {
            AnnotationTxt::open_path(path, must_exist, image_size, image_path, catalog, None)
                .map(Self::Txt)
        } else {
            AnnotationXml::open_xml_path(path, must_exist).map(Self::Xml)
        }
    }

    pub fn open_entry(
        entry: &ImageEntry,
        image_size: Option<(u64, u64)>,
        catalog: Option<&LabelCatalog>,
    ) -> Result<Self> {
        let target = entry.target()?;
        Self::open_path(
            &target,
            entry.xml.is_some(),
            image_size,
            Some(&entry.image),
            catalog,
        )
    }

    pub fn for_image(
        entry: &ImageEntry,
        width: u64,
        height: u64,
        embedded_boxes: &[LegacyIntBox],
        catalog: Option<&LabelCatalog>,
    ) -> Result<Self> {
        let mut doc = Self::open_entry(entry, Some((width, height)), catalog)?;
        if !doc.exists() {
            if let Some(sidecar_boxes) =
                AnnotationStore::load_boxes_if_exists(&entry.image, width, height)?
            {
                doc.set_boxes(sidecar_boxes);
            } else if !embedded_boxes.is_empty() {
                doc.set_boxes(AnnotationStore::validate_boxes(embedded_boxes, width, height)?);
            }
        }
        Ok(doc)
    }

    pub fn path(&self) -> &Path {
        match self {
            Self::Xml(d) => &d.path,
            Self::Txt(d) => &d.path,
        }
    }

    pub fn exists(&self) -> bool {
        match self {
            Self::Xml(d) => d.exists(),
            Self::Txt(d) => d.exists(),
        }
    }

    pub fn is_empty_for_auto_cleanup(&self) -> bool {
        match self {
            Self::Xml(d) => d.is_empty_for_auto_cleanup(),
            Self::Txt(d) => d.is_empty_for_auto_cleanup(),
        }
    }

    pub fn boxes(&self) -> &[AnnotationBox] {
        match self {
            Self::Xml(d) => &d.boxes,
            Self::Txt(d) => &d.boxes,
        }
    }

    pub fn set_boxes(&mut self, boxes: Vec<AnnotationBox>) {
        match self {
            Self::Xml(d) => d.boxes = boxes,
            Self::Txt(d) => d.boxes = boxes,
        }
    }

    pub fn save(&mut self, boxes: &[AnnotationBox], catalog: Option<&LabelCatalog>) -> Result<()> {
        match self {
            Self::Xml(d) => d.save(boxes),
            Self::Txt(d) => d.save(boxes, catalog),
        }
    }
}
