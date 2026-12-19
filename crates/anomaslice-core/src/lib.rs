pub mod catalog;
pub mod comparison;
pub mod dataset;
pub mod error;
pub mod fs_atomic;
pub mod image_engine;
pub mod metrics;
pub mod project;
pub mod slicer;
pub mod visual_export;
pub mod xml_annotations;
pub mod yolo_annotations;

pub use catalog::{AnnotationBox, AnnotationStore, LabelCatalog, LabelRecord, LegacyIntBox};
pub use comparison::{
    scan_dataset_metrics_parallel, CachedDirectoryLookup, ComparisonConfig, ComparisonSources,
    DatasetMetricsSummary, XmlPair,
};
pub use dataset::{is_label_file, label_dataset_root, scan_folder, ImageEntry};
pub use error::{AnomaError, Result};
pub use fs_atomic::{EXPORT_MARKER, EXPORT_PNG_KEY};
pub use image_engine::{
    is_decodable_image_header, probe_image_dimensions, DecodedImage, GridRect, ReviewGrid,
};
pub use metrics::{match_counts, match_pairs};
pub use project::{select_github_release, ProjectManager, ReleaseAssetInfo};
pub use slicer::{patch_coordinates, slice_image_parallel, GrayMask, SliceParams, SliceResult};
pub use visual_export::{
    export_dataset_parallel, render_visual_exports, ExportLayer, ExportMode, ExportRequest,
    ExportSummary,
};
pub use xml_annotations::{AnnotationDocument, AnnotationXml};
pub use yolo_annotations::{load_yolo_class_names, parse_yaml_names, AnnotationTxt};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs;
    use tempfile::TempDir;

    fn bx(x: f64, y: f64, w: f64, h: f64, label: &str) -> AnnotationBox {
        AnnotationBox::new(label, [x, y, w, h])
    }

    #[test]
    fn label_catalog_defaults_aliases_and_legacy_upgrade() {
        let cat = LabelCatalog::defaults();
        assert_eq!(cat.resolve(" 1 ").unwrap(), "掉漆");
        assert_eq!(cat.resolve("scratch").unwrap(), "划痕");
        assert_eq!(cat.resolve("待定1").unwrap(), "待定1");
        assert!(!cat.has_longer_token("1"));

        let custom = LabelCatalog::new(vec![
            LabelRecord {
                name: "裂纹".into(),
                aliases: vec!["1".into()],
            },
            LabelRecord {
                name: "气泡".into(),
                aliases: vec!["10".into()],
            },
        ])
        .unwrap();
        assert!(custom.has_longer_token("1"));
        assert!(!custom.has_longer_token("10"));

        // Old v0 0-based untouched defaults upgrade automatically to 1..4
        let old_cfg: serde_json::Map<String, serde_json::Value> = serde_json::from_value(
            serde_json::json!({
                "label_catalog": [
                    {"name": "掉漆", "aliases": ["0", "drop_paint"]},
                    {"name": "划痕", "aliases": ["1", "scratch"]},
                    {"name": "污渍", "aliases": ["2", "stain"]},
                    {"name": "其他", "aliases": ["3", "other"]}
                ]
            }),
        )
        .unwrap();
        let upgraded = LabelCatalog::from_config(&old_cfg, &LabelCatalog::empty()).unwrap();
        assert_eq!(upgraded, LabelCatalog::defaults());
    }

    #[test]
    fn xml_lossless_roundtrip_undo_restore_and_concurrency_guard() {
        let dir = TempDir::new().unwrap();
        let xml_path = dir.path().join("part.xml");
        let source = b"<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<!--original--><DefectDetection serial=\"S\"><RawCount>5</RawCount><Count>1</Count><Detections>\n<Detection index=\"1\" camera=\"A\"><x>02</x><y>3</y><width>4</width><height>5</height>\n<message>scratch</message><confidence>0.811000</confidence><sensor/></Detection>\n</Detections></DefectDetection>";
        fs::write(&xml_path, source).unwrap();

        let mut doc = AnnotationXml::open_xml_path(&xml_path, true).unwrap();
        let orig = doc.boxes.clone();
        assert_eq!(orig.len(), 1);
        assert_eq!(orig[0].bbox, [2.0, 3.0, 4.0, 5.0]);
        assert_eq!(orig[0].confidence, "0.811000");

        // Unchanged save is a strict byte-for-byte no-op.
        doc.save(&orig).unwrap();
        assert_eq!(fs::read(&xml_path).unwrap(), source);

        // Saving empty list deletes file; saving original again restores comment, camera="A", "02", confidence, and <sensor/>!
        doc.save(&[]).unwrap();
        assert!(!xml_path.exists());
        assert!(!doc.exists());

        doc.save(&orig).unwrap();
        let restored = String::from_utf8(fs::read(&xml_path).unwrap()).unwrap();
        assert!(restored.contains("<!--original-->"));
        assert!(restored.contains("camera=\"A\""));
        assert!(restored.contains("<x>02</x>"));
        assert!(restored.contains("<confidence>0.811000</confidence>"));
        assert!(restored.contains("<sensor/>"));

        // Concurrent modification guard prevents silent overwrite.
        let mut stale = AnnotationXml::open_xml_path(&xml_path, true).unwrap();
        let mut edited = orig.clone();
        edited.push(bx(10.0, 20.0, 30.0, 40.0, "划痕"));
        doc.save(&edited).unwrap();
        let err = stale.save(&[]).unwrap_err();
        assert!(err.to_string().contains("其他程序"));
    }

    #[test]
    fn yolo_five_and_six_columns_bom_crlf_and_yaml_variants() {
        let dir = TempDir::new().unwrap();
        let cat = LabelCatalog::defaults();
        let txt_path = dir.path().join("sample.txt");
        let mut raw = vec![0xef, 0xbb, 0xbf];
        raw.extend_from_slice(
            b"2 0.238830 0.409505 0.137455 0.108820\r\n1 0.964204 0.943299 0.071593 0.113402 0.8750\r\n",
        );
        fs::write(&txt_path, &raw).unwrap();

        let mut doc = AnnotationDocument::open_path(
            &txt_path,
            true,
            Some((1024, 1024)),
            None,
            Some(&cat),
        )
        .unwrap();
        let orig = doc.boxes().to_vec();
        assert_eq!(orig[0].label, "污渍");
        assert_eq!(orig[1].label, "划痕");
        assert_eq!(orig[1].confidence, "0.8750");

        // Unchanged save preserves exact bytes
        doc.save(&orig, Some(&cat)).unwrap();
        assert_eq!(fs::read(&txt_path).unwrap(), raw);

        // Rename second box preserves BOM, CRLF, untouched coordinates, and confidence token!
        let mut edited = orig.clone();
        edited[1].label = "掉漆".to_string();
        doc.save(&edited, Some(&cat)).unwrap();
        let saved = fs::read(&txt_path).unwrap();
        assert!(saved.starts_with(b"\xef\xbb\xbf"));
        let decoded = std::str::from_utf8(&saved[3..]).unwrap();
        assert_eq!(
            decoded,
            "2 0.238830 0.409505 0.137455 0.108820\r\n0 0.964204 0.943299 0.071593 0.113402 0.8750\r\n"
        );

        // Delete & undo restore exact bytes
        doc.save(&[], Some(&cat)).unwrap();
        assert!(!txt_path.exists());
        doc.save(&orig, Some(&cat)).unwrap();
        assert_eq!(fs::read(&txt_path).unwrap(), raw);

        // All 4 YAML formats
        assert_eq!(
            parse_yaml_names("names:\n  - alpha\n  - beta\n"),
            BTreeMap::from([(0, "alpha".into()), (1, "beta".into())])
        );
        assert_eq!(
            parse_yaml_names("names: ['fod_screw', \"fod_washer\"] # comment\n"),
            BTreeMap::from([(0, "fod_screw".into()), (1, "fod_washer".into())])
        );
        assert_eq!(
            parse_yaml_names("names: {0: cls_a, 2: 'cls_c'}\n"),
            BTreeMap::from([(0, "cls_a".into()), (2, "cls_c".into())])
        );
    }

    #[test]
    fn detection_metrics_exhaustive_3x3_and_extreme_floats() {
        // Underflow and overflow resilience
        for size in [1e-300_f64, 1e300_f64] {
            let gt = [bx(0.0, 0.0, size, size, "划痕")];
            assert_eq!(
                match_pairs(&gt, &[bx(size / 2.0, 0.0, size, size, "划痕")], 0.5).unwrap(),
                vec![(0, 0)]
            );
            assert!(match_pairs(&gt, &[bx(size, 0.0, size, size, "划痕")], 0.0)
                .unwrap()
                .is_empty());
        }

        // Exact half boundary 6*11 / (11*12) = 0.5
        assert_eq!(
            match_pairs(
                &[bx(0.0, 0.0, 11.0, 12.0, "a")],
                &[bx(5.0, 1.0, 11.0, 12.0, "b")],
                0.5
            )
            .unwrap(),
            vec![(0, 0)]
        );

        // Exhaustive check across all 511 non-empty 3x3 bipartite graphs!
        let indices: Vec<(usize, usize)> = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .collect();
        let perms = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for mask in 1u32..512 {
            let mut edges = Vec::new();
            let mut weight_map = BTreeMap::new();
            for (k, &(i, j)) in indices.iter().enumerate() {
                if (mask & (1 << k)) != 0 {
                    let w = (((mask as usize + k * 3) % 8) + 1) as f64 / 8.0;
                    edges.push((i, j, w));
                    weight_map.insert((i, j), w);
                }
            }
            let actual = crate::metrics::component_pairs(&edges);
            let actual_count = actual.len();
            let actual_sum: f64 = actual.iter().map(|p| weight_map[p]).sum();

            let mut best_count = 0usize;
            let mut best_sum = 0.0_f64;
            for perm in &perms {
                let mut c = 0usize;
                let mut s = 0.0_f64;
                for (i, &j) in perm.iter().enumerate() {
                    if let Some(&w) = weight_map.get(&(i, j)) {
                        c += 1;
                        s += w;
                    }
                }
                if c > best_count || (c == best_count && s > best_sum + 1e-12) {
                    best_count = c;
                    best_sum = s;
                }
            }
            assert_eq!(actual_count, best_count, "mask={mask}");
            assert!((actual_sum - best_sum).abs() < 1e-12, "mask={mask}");
        }
    }

    #[test]
    fn large_image_6000x6000_integral_mask_and_parallel_slicing() {
        // Test above the 5120x5120 typical size to verify zero 32-bit/resolution bottlenecks!
        let dir = TempDir::new().unwrap();
        let width = 6000u64;
        let height = 5400u64;
        let img = DecodedImage::solid_bgra(width, height, 60, 90, 120, 255).unwrap();
        let mut mask = GrayMask::new_zeroed(width, height).unwrap();
        mask.fill_rect_inclusive(
            GridRect {
                x: 1024,
                y: 1024,
                width: 1023,
                height: 1023,
            },
            255,
        );
        assert_eq!(mask.count_marked_pixels(None), 1024 * 1024);

        let sat = mask.build_integral();
        assert_eq!(sat.count_rect(1024, 1024, 1024, 1024), 1024 * 1024);
        assert_eq!(sat.count_rect(0, 0, 1024, 1024), 0);

        let overview = img.downsample_overview(1024).unwrap();
        assert!(overview.width <= 1024 && overview.height <= 1024);

        // Parallel slice on a 1024x1024 region image
        let small_img = DecodedImage::solid_bgra(1024, 1024, 40, 80, 160, 255).unwrap();
        let mut small_mask = GrayMask::new_zeroed(1024, 1024).unwrap();
        small_mask.fill_rect_inclusive(
            GridRect {
                x: 0,
                y: 0,
                width: 255,
                height: 255,
            },
            255,
        );
        let normal_dir = dir.path().join("Normal");
        let abnormal_dir = dir.path().join("Abnormal");
        let res = slice_image_parallel(
            &small_img,
            Some(&small_mask),
            &SliceParams {
                patch_w: 256,
                patch_h: 256,
                stride: 256,
                threshold: 0.01,
                normal_dir: normal_dir.clone(),
                abnormal_dir: abnormal_dir.clone(),
                save_mask: false,
                mask_dir: None,
                base_name: "高清样本".into(),
            },
            None,
            |_| {},
        )
        .unwrap();
        assert_eq!(res.abnormal_paths.len(), 1);
        assert_eq!(res.normal_paths.len(), 15);
        assert!(crate::fs_atomic::png_has_export_marker(&res.abnormal_paths[0]));
    }

    #[test]
    fn scan_folder_yolo_mirror_comparison_and_lazy_project() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();

        for split in ["train", "test"] {
            let img_dir = root.join("images").join(split);
            let lbl_dir = root.join("labels").join(split);
            fs::create_dir_all(&img_dir).unwrap();
            fs::create_dir_all(&lbl_dir).unwrap();
            let img_path = img_dir.join("dup.png");
            let (_, _, rgba) = DecodedImage::solid_bgra(64, 64, 10, 20, 30, 255)
                .unwrap()
                .crop_to_rgba8(0, 0, 64, 64)
                .unwrap();
            crate::fs_atomic::save_png_atomic(&img_path, 64, 64, png::ColorType::Rgba, &rgba, false)
                .unwrap();
            fs::write(lbl_dir.join("dup.txt"), "0 0.5 0.5 0.25 0.25\n").unwrap();
        }
        fs::write(root.join("labels/test/classes.txt"), "掉漆\n划痕\n").unwrap();

        // Also place an exported patch inside root; scan_folder must skip it because of AnomaSlice-Export=1!
        let (_, _, exp_rgba) = DecodedImage::solid_bgra(32, 32, 0, 0, 0, 255)
            .unwrap()
            .crop_to_rgba8(0, 0, 32, 32)
            .unwrap();
        crate::fs_atomic::save_png_atomic(
            &root.join("images/test/dup_0_0.png"),
            32,
            32,
            png::ColorType::Rgba,
            &exp_rgba,
            true,
        )
        .unwrap();

        let entries = scan_folder(root, true, None, None).unwrap();
        assert_eq!(entries.len(), 2);

        // Parallel dataset recall scan
        let pred_dir = root.join("predictions");
        fs::create_dir_all(pred_dir.join("images/train")).unwrap();
        fs::create_dir_all(pred_dir.join("images/test")).unwrap();
        fs::write(
            pred_dir.join("images/train/dup.txt"),
            "0 0.5 0.5 0.25 0.25 0.95\n",
        )
        .unwrap();
        let imgs: Vec<_> = entries.iter().map(|e| e.image.clone()).collect();
        let comp = ComparisonSources::new(&imgs[0], None, Some(&pred_dir), &imgs, Some(root)).unwrap();
        assert!(comp.protects_prediction(&pred_dir.join("images/train/dup.txt")));
        let summary =
            scan_dataset_metrics_parallel(&imgs, &comp, 0.5, Some(&LabelCatalog::defaults()), None)
                .unwrap();
        assert_eq!(summary.total_gt, 2);
        assert_eq!(summary.total_matched, 1);
        assert_eq!(summary.total_predicted, 1);

        // Lazy project save & reload
        let mut pm = ProjectManager::new();
        let str_imgs: Vec<String> = imgs.iter().map(|p| p.to_string_lossy().into_owned()).collect();
        pm.set_images(str_imgs.clone());
        // Duplicate stem `dup` gets unique ~sha256 patch stems
        assert_ne!(pm.patch_stem(&str_imgs[0]), pm.patch_stem(&str_imgs[1]));
        let mut mask = GrayMask::new_zeroed(64, 64).unwrap();
        mask.fill_rect_inclusive(
            GridRect {
                x: 0,
                y: 0,
                width: 15,
                height: 15,
            },
            255,
        );
        let proj_file = root.join("project.json");
        let cfg = serde_json::Map::new();
        pm.save_project(&proj_file, 0, &cfg, &[], &[], Some(&mask))
            .unwrap();

        let mut loaded_pm = ProjectManager::new();
        loaded_pm.load_project(&proj_file).unwrap();
        let restored_mask = loaded_pm.get_mask(&str_imgs[0]).unwrap().unwrap();
        assert_eq!(restored_mask.count_marked_pixels(None), 16 * 16);
    }
}
