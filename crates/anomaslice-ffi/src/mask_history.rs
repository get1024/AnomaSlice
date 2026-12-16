use super::{Arc, DecodedImage, GrayMask, GridRect, VecDeque};

// Undo and redo exchange only the affected pixels. Rectangles here are half-open,
// including the shared boundary pixel of adjacent cells in the legacy editor.
struct Patch {
    rect: GridRect,
    bytes: Vec<u8>,
}

pub(super) struct Overlay {
    path: String,
    alpha: u8,
    max_dim: u64,
    image: Arc<DecodedImage>,
    // At most one previous frame per engine, with the area changed since it was drawn.
    previous: Option<(Arc<DecodedImage>, GridRect)>,
}

pub(super) struct MaskHistory {
    pub current: GrayMask,
    saved: GrayMask,
    pub marked: u64,
    different: u64,
    undo: VecDeque<Patch>,
    redo: Vec<Patch>,
    pending: Option<GridRect>,
}

fn union(a: GridRect, b: GridRect) -> GridRect {
    let x = a.x.min(b.x);
    let y = a.y.min(b.y);
    GridRect {
        x,
        y,
        width: (a.x + a.width).max(b.x + b.width) - x,
        height: (a.y + a.height).max(b.y + b.height) - y,
    }
}

impl MaskHistory {
    pub fn new(mask: GrayMask) -> Self {
        Self {
            marked: mask.count_marked_pixels(None),
            saved: mask.clone(),
            current: mask,
            different: 0,
            undo: VecDeque::new(),
            redo: Vec::new(),
            pending: None,
        }
    }

    pub fn mark_saved(&mut self) {
        self.saved.clone_from(&self.current);
        self.different = 0;
    }

    pub fn is_dirty(&self) -> bool {
        self.different != 0
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    fn exchange(&mut self, mut patch: Patch) -> Patch {
        let r = patch.rect;
        let w = r.width as usize;
        let stride = self.current.width as usize;
        for (i, row) in patch.bytes.chunks_exact_mut(w).enumerate() {
            let start = (r.y as usize + i) * stride + r.x as usize;
            let pixels = &mut self.current.data[start..start + w];
            let saved = &self.saved.data[start..start + w];
            for ((old, new), base) in pixels.iter_mut().zip(row).zip(saved) {
                self.marked = self.marked - u64::from(*old != 0) + u64::from(*new != 0);
                self.different =
                    self.different - u64::from(*old != *base) + u64::from(*new != *base);
                std::mem::swap(old, new);
            }
        }
        self.pending = Some(self.pending.map_or(r, |prev| union(prev, r)));
        patch
    }

    pub fn fill(&mut self, mut rect: GridRect, value: u8) {
        rect.width = rect
            .width
            .saturating_add(1)
            .min(self.current.width - rect.x);
        rect.height = rect
            .height
            .saturating_add(1)
            .min(self.current.height - rect.y);
        if rect.width == 0 || rect.height == 0 {
            return;
        }
        let patch = self.exchange(Patch {
            rect,
            bytes: vec![value; (rect.width * rect.height) as usize],
        });
        if self.undo.len() == 20 {
            self.undo.pop_front();
        }
        self.undo.push_back(patch);
        self.redo.clear();
    }

    pub fn clear(&mut self) {
        self.fill(
            GridRect {
                x: 0,
                y: 0,
                width: self.current.width,
                height: self.current.height,
            },
            0,
        );
    }

    pub fn undo(&mut self) {
        if let Some(p) = self.undo.pop_back() {
            let inverse = self.exchange(p);
            self.redo.push(inverse);
        }
    }

    pub fn redo(&mut self) {
        if let Some(p) = self.redo.pop() {
            let inverse = self.exchange(p);
            self.undo.push_back(inverse);
        }
    }

    pub fn render(
        &mut self,
        cache: &mut Option<Overlay>,
        path: &str,
        max_dim: u64,
        alpha: u8,
    ) -> Arc<DecodedImage> {
        let mask = &self.current;
        let scale = if max_dim == 0 {
            1.0
        } else {
            (mask.width.max(mask.height) as f64 / max_dim.max(64) as f64).max(1.0)
        };
        let width = ((mask.width as f64 / scale).round() as u64).max(1);
        let height = ((mask.height as f64 / scale).round() as u64).max(1);
        let mut region = self.pending.take();
        if cache
            .as_ref()
            .is_none_or(|c| c.path != path || c.alpha != alpha || c.max_dim != max_dim)
        {
            *cache = None;
            region = None;
        } else if region.is_none() {
            return cache.as_ref().unwrap().image.clone();
        }
        // Never modify a buffer still owned by a CGDataProvider or other FFI client.
        let slot = cache.get_or_insert_with(|| Overlay {
            path: path.to_owned(),
            max_dim,
            alpha,
            previous: None,
            image: Arc::new(DecodedImage {
                width,
                height,
                bgra: vec![0; (width * height * 4) as usize],
            }),
        });
        if let Some(changed) = region {
            if Arc::strong_count(&slot.image) > 1 {
                // Alternate buffers while the compositor holds the last frame.
                // If both are still visible, copy on write instead.
                if let Some((mut prior, missed)) = slot.previous.take() {
                    if Arc::strong_count(&prior) == 1 {
                        std::mem::swap(&mut prior, &mut slot.image);
                        region = Some(union(missed, changed));
                        slot.previous = Some((prior, changed));
                    }
                }
                if slot.previous.is_none() {
                    slot.previous = Some((slot.image.clone(), changed));
                }
            } else {
                slot.previous = None;
            }
        }
        let image = Arc::make_mut(&mut slot.image);
        let (x0, x1, y0, y1) = if let Some(r) = region {
            // Use the exact same floating-point sample positions as full rendering.
            let bound = |limit: u64, target: u64| {
                let (mut lo, mut hi) = (0, limit);
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if ((mid as f64 * scale) as u64) < target {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                lo
            };
            (
                bound(width, r.x),
                bound(width, r.x + r.width),
                bound(height, r.y),
                bound(height, r.y + r.height),
            )
        } else {
            (0, width, 0, height)
        };
        let columns: Vec<_> = (x0..x1)
            .map(|x| ((x as f64 * scale) as u64).min(mask.width - 1) as usize)
            .collect();
        for y in y0..y1 {
            let sy = ((y as f64 * scale) as u64).min(mask.height - 1);
            let row = &mask.data[(sy * mask.width) as usize..((sy + 1) * mask.width) as usize];
            let dest =
                &mut image.bgra[((y * width + x0) * 4) as usize..((y * width + x1) * 4) as usize];
            for (px, &x) in dest.chunks_exact_mut(4).zip(&columns) {
                let a = (row[x] as u16 * alpha as u16 / 255) as u8;
                px.copy_from_slice(&[0, 0, a, a]);
            }
        }
        slot.image.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anomaslice_core::ReviewGrid;
    #[test]
    fn history_availability_tracks_clear_and_new_edits() {
        let mut mask = MaskHistory::new(GrayMask::new_zeroed(8, 8).unwrap());
        let cell = ReviewGrid::new(8, 8, 4).cell(0).unwrap();
        assert!(!mask.can_undo() && !mask.can_redo());
        mask.fill(cell, 255);
        mask.clear();
        assert!(mask.can_undo() && !mask.can_redo());
        assert_eq!(mask.marked, 0);
        mask.undo();
        assert!(mask.can_undo() && mask.can_redo());
        assert!(mask.marked > 0);
        mask.undo();
        assert!(!mask.can_undo() && mask.can_redo());
        mask.fill(cell, 128);
        assert!(!mask.can_redo());
    }

    #[test]
    fn retained_frames_match_full_redraw() {
        let mut h = MaskHistory::new(GrayMask::new_zeroed(317, 205).unwrap());
        let grid = ReviewGrid::new(317, 205, 43);
        let mut cache = None;
        let mut last = h.render(&mut cache, "a", 101, 255);
        for i in 0..grid.len() {
            let original = last.bgra.clone();
            h.fill(grid.cell(i).unwrap(), (i + 1) as u8);
            let new = h.render(&mut cache, "a", 101, 255);
            assert_eq!(original, last.bgra);
            assert_eq!(
                new.bgra,
                MaskHistory::new(h.current.clone())
                    .render(&mut None, "a", 101, 255)
                    .bgra
            );
            last = new;
        }
    }

    #[test]
    fn overlapping_cells_save_history_and_shared_buffers() {
        let grid = ReviewGrid::new(191, 139, 32);
        let mut reference = GrayMask::new_zeroed(191, 139).unwrap();
        let mut h = MaskHistory::new(reference.clone());
        let mut cache = None;
        let initial = h.render(&mut cache, "a", 83, 122);
        let mut saved = reference.clone();
        let mut history = vec![];
        for i in 0..36 {
            let cell = grid.cell((i * 7) % grid.len()).unwrap();
            let value = [0, 128, 255][i as usize % 3];
            history.push(reference.clone());
            reference.fill_rect_inclusive(cell, value);
            h.fill(cell, value);
            if i == 22 {
                h.mark_saved();
                saved = reference.clone();
            }
            assert_eq!(h.current, reference);
            assert_eq!(h.marked, reference.count_marked_pixels(None));
            assert_eq!(h.is_dirty(), reference != saved);
            let actual = h.render(&mut cache, "a", 83, 122);
            let expected = MaskHistory::new(reference.clone()).render(&mut None, "a", 83, 122);
            assert_eq!(actual.bgra, expected.bgra);
        }
        assert!(initial.bgra.iter().all(|&b| b == 0));
        for _ in 0..20 {
            h.undo();
            let old = history.pop().unwrap();
            assert_eq!(h.current, old);
            assert_eq!(h.is_dirty(), old != saved);
            assert_eq!(h.marked, old.count_marked_pixels(None));
        }
        let before = h.current.clone();
        h.undo();
        assert_eq!(before, h.current);
        h.redo();
        h.clear();
        assert_eq!(h.marked, 0);
        h.undo();
        h.undo();
        assert_eq!(before, h.current);
        h.redo();
        h.redo();
        assert_eq!(h.marked, 0);
        assert!(h
            .render(&mut cache, "a", 83, 122)
            .bgra
            .iter()
            .all(|&b| b == 0));
    }
}
