use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

use crate::catalog::AnnotationBox;
use crate::error::{AnomaError, Result};

fn axis_overlap(a: f64, width: f64, b: f64, other_width: f64) -> f64 {
    if a <= b {
        other_width.min(width - (b - a))
    } else {
        width.min(other_width - (a - b))
    }
}

#[derive(Clone, Copy)]
struct SweepEvent {
    x: f64,
    opening: bool,
    side: usize,
    index: usize,
}

impl PartialEq for SweepEvent {
    fn eq(&self, other: &Self) -> bool {
        self.x.to_bits() == other.x.to_bits()
            && self.opening == other.opening
            && self.side == other.side
            && self.index == other.index
    }
}

impl Eq for SweepEvent {}

impl PartialOrd for SweepEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SweepEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        // At equal x, remove ends (opening == false) before adding starts (opening == true).
        self.x
            .total_cmp(&other.x)
            .then_with(|| self.opening.cmp(&other.opening))
            .then_with(|| self.side.cmp(&other.side))
            .then_with(|| self.index.cmp(&other.index))
    }
}

fn eligible_pairs(
    gt_boxes: &[AnnotationBox],
    prediction_boxes: &[AnnotationBox],
    min_coverage: f64,
) -> Result<Vec<(usize, usize, f64)>> {
    if !min_coverage.is_finite() || !(0.0..=1.0).contains(&min_coverage) {
        return Err(AnomaError::validation("覆盖率阈值须在 0 和 1 之间。"));
    }

    let sides = [gt_boxes, prediction_boxes];
    let mut rectangles: [Vec<[f64; 4]>; 2] = [
        Vec::with_capacity(gt_boxes.len()),
        Vec::with_capacity(prediction_boxes.len()),
    ];
    let mut events = Vec::with_capacity((gt_boxes.len() + prediction_boxes.len()) * 2);

    for (side, boxes) in sides.iter().enumerate() {
        for (index, item) in boxes.iter().enumerate() {
            let [x, y, width, height] = item.bbox;
            rectangles[side].push([x, y, width, height]);
            if width > 0.0 && height > 0.0 && x.is_finite() && y.is_finite() && width.is_finite() && height.is_finite() {
                let end = (x + width).next_up();
                events.push(SweepEvent {
                    x,
                    opening: true,
                    side,
                    index,
                });
                events.push(SweepEvent {
                    x: end,
                    opening: false,
                    side,
                    index,
                });
            }
        }
    }

    events.sort_unstable();

    let mut active: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    let mut pairs = Vec::new();

    for ev in events {
        if !ev.opening {
            if let Some(pos) = active[ev.side].iter().position(|&idx| idx == ev.index) {
                active[ev.side].swap_remove(pos);
            }
            continue;
        }
        let [x, y, width, height] = rectangles[ev.side][ev.index];
        let other_side = 1 - ev.side;
        for &other in &active[other_side] {
            let [x2, y2, width2, height2] = rectangles[other_side][other];
            let overlap_y = axis_overlap(y, height, y2, height2);
            let overlap_x = axis_overlap(x, width, x2, width2);
            if overlap_x <= 0.0 || overlap_y <= 0.0 {
                continue;
            }
            let intersection = overlap_x * overlap_y;
            let smaller_area = (width * height).min(width2 * height2);
            let coverage = if intersection >= f64::MIN_POSITIVE && smaller_area.is_finite() {
                intersection / smaller_area
            } else {
                ((overlap_x / width) * (overlap_y / height))
                    .max((overlap_x / width2) * (overlap_y / height2))
            };
            if coverage >= min_coverage {
                let (gt, pred) = if ev.side == 1 {
                    (other, ev.index)
                } else {
                    (ev.index, other)
                };
                pairs.push((gt, pred, coverage));
            }
        }
        active[ev.side].push(ev.index);
    }

    Ok(pairs)
}

#[derive(Clone, Copy)]
struct FlowEdge {
    to: usize,
    reverse: usize,
    cost: i128,
    available: bool,
}

fn add_edge(graph: &mut [Vec<FlowEdge>], start: usize, end: usize, cost: i128) -> usize {
    let rev_idx_at_end = graph[end].len();
    let fwd_idx_at_start = graph[start].len();
    graph[start].push(FlowEdge {
        to: end,
        reverse: rev_idx_at_end,
        cost,
        available: true,
    });
    graph[end].push(FlowEdge {
        to: start,
        reverse: fwd_idx_at_start,
        cost: -cost,
        available: false,
    });
    fwd_idx_at_start
}

fn augment(graph: &mut [Vec<FlowEdge>], source: usize, sink: usize, potential: &mut [i128]) -> bool {
    let n = graph.len();
    let mut distance = vec![i128::MAX; n];
    let mut previous: Vec<Option<(usize, usize)>> = vec![None; n];
    distance[source] = 0;

    let mut queue: BinaryHeap<Reverse<(i128, usize)>> = BinaryHeap::new();
    queue.push(Reverse((0, source)));

    while let Some(Reverse((cost, node))) = queue.pop() {
        if cost != distance[node] {
            continue;
        }
        for (edge_idx, edge) in graph[node].iter().enumerate() {
            if !edge.available {
                continue;
            }
            let candidate = cost + edge.cost + potential[node] - potential[edge.to];
            if candidate < distance[edge.to] {
                distance[edge.to] = candidate;
                previous[edge.to] = Some((node, edge_idx));
                queue.push(Reverse((candidate, edge.to)));
            }
        }
    }

    if previous[sink].is_none() {
        return false;
    }

    for (node, &cost) in distance.iter().enumerate() {
        if cost != i128::MAX {
            potential[node] += cost;
        }
    }

    let mut node = sink;
    while node != source {
        let (parent, edge_idx) = previous[node].expect("reachable node has parent");
        let rev_idx = graph[parent][edge_idx].reverse;
        graph[parent][edge_idx].available = false;
        graph[node][rev_idx].available = true;
        node = parent;
    }
    true
}

/// Exact integer cost scaling for IEEE-754 floats in `[0.0, 1.0]`.
/// Scaling by `2^62` preserves full 53-bit IEEE-754 mantissa precision without rounding cycles.
const SCORE_SCALE: i128 = 1_i128 << 62;

fn score_to_cost(score: f64) -> i128 {
    let clamped = score.clamp(0.0, 1.0);
    // Decompose normal binary float exactly when exponent >= -62 so binary rationals like 3/4, 1/8, 0.5 are exact.
    if clamped == 0.0 {
        return SCORE_SCALE;
    }
    if clamped == 1.0 {
        return 0;
    }
    let bits = clamped.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = (bits & ((1u64 << 52) - 1)) | if exp_bits > 0 { 1u64 << 52 } else { 0 };
    let exp = if exp_bits > 0 {
        exp_bits - 1023 - 52
    } else {
        1 - 1023 - 52
    };
    let shift = 62 + exp;
    let scaled = if shift >= 0 {
        (frac as i128) << (shift as u32)
    } else if -shift < 64 {
        (frac as i128) >> ((-shift) as u32)
    } else {
        0
    };
    (SCORE_SCALE - scaled).max(0)
}

pub fn component_pairs(edges: &[(usize, usize, f64)]) -> Vec<(usize, usize)> {
    let mut gt_ids: Vec<usize> = edges.iter().map(|e| e.0).collect();
    gt_ids.sort_unstable();
    gt_ids.dedup();

    let mut pred_ids: Vec<usize> = edges.iter().map(|e| e.1).collect();
    pred_ids.sort_unstable();
    pred_ids.dedup();

    if gt_ids.len() == 1 || pred_ids.len() == 1 {
        // Follow Python `max(edges, key=lambda edge: edge[2])`: first maximum wins ties.
        let mut best = edges[0];
        for &edge in &edges[1..] {
            if edge.2 > best.2 {
                best = edge;
            }
        }
        return vec![(best.0, best.1)];
    }

    let gt_node: HashMap<usize, usize> = gt_ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let pred_node: HashMap<usize, usize> = pred_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, gt_ids.len() + i))
        .collect();

    let source = gt_ids.len() + pred_ids.len();
    let sink = source + 1;
    let mut graph = vec![Vec::new(); sink + 1];

    for &node in gt_node.values() {
        add_edge(&mut graph, source, node, 0);
    }
    for &node in pred_node.values() {
        add_edge(&mut graph, node, sink, 0);
    }

    let mut assignments = Vec::with_capacity(edges.len());
    for &(gt, pred, score) in edges {
        let u = gt_node[&gt];
        let v = pred_node[&pred];
        let edge_idx = add_edge(&mut graph, u, v, score_to_cost(score));
        assignments.push((gt, pred, u, edge_idx));
    }

    let mut potential = vec![0_i128; graph.len()];
    while augment(&mut graph, source, sink, &mut potential) {}

    assignments
        .into_iter()
        .filter(|&(_, _, u, edge_idx)| !graph[u][edge_idx].available)
        .map(|(gt, pred, _, _)| (gt, pred))
        .collect()
}

/// Return matched `(gt_index, pred_index)` pairs maximizing match cardinality first, then total small-box coverage.
pub fn match_pairs(
    gt_boxes: &[AnnotationBox],
    prediction_boxes: &[AnnotationBox],
    min_coverage: f64,
) -> Result<Vec<(usize, usize)>> {
    let eligible = eligible_pairs(gt_boxes, prediction_boxes, min_coverage)?;
    let mut by_gt: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::new();
    let mut by_pred: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut gt_seed_order = Vec::new();

    for (gt, pred, score) in eligible {
        let entry = by_gt.entry(gt).or_insert_with(|| {
            gt_seed_order.push(gt);
            Vec::new()
        });
        entry.push((gt, pred, score));
        by_pred.entry(pred).or_default().push(gt);
    }

    let mut pairs = Vec::new();
    let mut seen_gt = HashSet::new();
    let mut seen_pred = HashSet::new();

    for seed in gt_seed_order {
        if !seen_gt.insert(seed) {
            continue;
        }
        let mut pending = vec![seed];
        let mut edges = Vec::new();
        while let Some(gt) = pending.pop() {
            if let Some(gt_edges) = by_gt.get(&gt) {
                edges.extend_from_slice(gt_edges);
                for &(_, pred, _) in gt_edges {
                    if seen_pred.insert(pred) {
                        if let Some(neighbors) = by_pred.get(&pred) {
                            for &neighbor in neighbors {
                                if seen_gt.insert(neighbor) {
                                    pending.push(neighbor);
                                }
                            }
                        }
                    }
                }
            }
        }
        pairs.extend(component_pairs(&edges));
    }

    pairs.sort_unstable();
    Ok(pairs)
}

pub fn maximum_match_count(neighbors: &[Vec<usize>], prediction_count: usize) -> usize {
    let mut gt_match = vec![usize::MAX; neighbors.len()];
    let mut pred_owner = vec![usize::MAX; prediction_count];
    let mut count = 0usize;

    for (root, candidates) in neighbors.iter().enumerate() {
        if count == prediction_count {
            break;
        }
        if candidates.is_empty() {
            continue;
        }
        let mut pending = VecDeque::new();
        pending.push_back(root);
        let mut parent: HashMap<usize, usize> = HashMap::new();

        'bfs: while let Some(gt) = pending.pop_front() {
            for &pred in &neighbors[gt] {
                if parent.contains_key(&pred) {
                    continue;
                }
                parent.insert(pred, gt);
                if pred_owner[pred] != usize::MAX {
                    pending.push_back(pred_owner[pred]);
                    continue;
                }
                let mut cur_pred = pred;
                while cur_pred != usize::MAX {
                    let cur_gt = parent[&cur_pred];
                    pred_owner[cur_pred] = cur_gt;
                    let prev_pred = gt_match[cur_gt];
                    gt_match[cur_gt] = cur_pred;
                    cur_pred = prev_pred;
                }
                count += 1;
                break 'bfs;
            }
        }
    }

    count
}

/// Return `(true_positives, gt_count, prediction_count)` without ranking coverage ties.
pub fn match_counts(
    gt_boxes: &[AnnotationBox],
    prediction_boxes: &[AnnotationBox],
    min_coverage: f64,
) -> Result<(usize, usize, usize)> {
    let eligible = eligible_pairs(gt_boxes, prediction_boxes, min_coverage)?;
    let mut neighbors = vec![Vec::new(); gt_boxes.len()];
    for (gt, pred, _) in eligible {
        neighbors[gt].push(pred);
    }
    let tp = maximum_match_count(&neighbors, prediction_boxes.len());
    Ok((tp, gt_boxes.len(), prediction_boxes.len()))
}
