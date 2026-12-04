"""YOLO 4 candidates reproducibility fingerprint DB (2026-07-21).

Each row pins a sub-model's best.pt + args.yaml + the upstream training
data.yaml + split_summary.json (when applicable). Training environment
pin is in docs/repro_yolo_4_candidates.md.

This file is loaded by scripts/repro_check_yolo.py for byte-identical
verification.
"""
from __future__ import annotations

# Path convention on Windows: F:/AI/fire_project/...
# On the cloud/cloud-rig the same roots are read via f-string paths.

# Base Ultralytics yolo11n pretrained weights (record the upstream file).
# Captured from C:/Users/34756/Desktop/人工智能挑战赛/yolo11n.pt (2026-07-21).
BASE_MODEL_PATH = "C:/Users/34756/Desktop/人工智能挑战赛/yolo11n.pt"
BASE_MODEL_NOTE = (
    "Ultralytics yolo11n pretrained weights. On 2026-07-21 the file at "
    "BASE_MODEL_PATH is 9.16 MB. SHA256 is recorded in this DB after "
    "`scripts/repro_check_yolo.py --record-base-sha` is run."
)

# Seven training runs that back the 4 candidates in
# configs/candidates_val.yaml. Three datasets were used; not all runs
# share a dataset. data_yaml + split_summary are pinned per run.
RUNS = [
    {
        "name": "yolo11n_baseline_seed20260626",
        "weights_path": "F:/AI/fire_project/runs/yolo11n_baseline_seed20260626/weights/best.pt",
        "args_yaml_path": "F:/AI/fire_project/runs/yolo11n_baseline_seed20260626/args.yaml",
        "results_csv_path": "F:/AI/fire_project/runs/yolo11n_baseline_seed20260626/results.csv",
        "train_data_dir": "F:/AI/fire_project/datasets/fire_yolo",
        "data_yaml_path": "F:/AI/fire_project/datasets/fire_yolo/data.yaml",
        "split_summary_path": "F:/AI/fire_project/datasets/fire_yolo/split_summary.json",
        "purpose": "trigger model + slice model for risk_aware_slicecomp_conf014; primary for fusion6nano_conf007 ensemble baseline",
    },
    {
        "name": "yolo11n_img640_seed20260628_lr003",
        "weights_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260628_lr003/weights/best.pt",
        "args_yaml_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260628_lr003/args.yaml",
        "results_csv_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260628_lr003/results.csv",
        "train_data_dir": "F:/AI/fire_project/datasets/fire_yolo_seed20260628",
        "data_yaml_path": "F:/AI/fire_project/datasets/fire_yolo_seed20260628/data.yaml",
        "split_summary_path": "F:/AI/fire_project/datasets/fire_yolo_seed20260628/split_summary.json",
        "purpose": "sub-model for fusion6nano_conf007 ensemble (weight 0.1)",
    },
    {
        "name": "yolo11n_img640_seed20260630_lr003",
        "weights_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260630_lr003/weights/best.pt",
        "args_yaml_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260630_lr003/args.yaml",
        "results_csv_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260630_lr003/results.csv",
        "train_data_dir": "F:/AI/fire_project/datasets/fire_yolo_seed20260630",
        "data_yaml_path": "F:/AI/fire_project/datasets/fire_yolo_seed20260630/data.yaml",
        "split_summary_path": "F:/AI/fire_project/datasets/fire_yolo_seed20260630/split_summary.json",
        "purpose": "sub-model for fusion6nano_conf007 ensemble (weight 0.4)",
    },
    {
        "name": "yolo11n_img640_seed20260631_lr003",
        "weights_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260631_lr003/weights/best.pt",
        "args_yaml_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260631_lr003/args.yaml",
        "results_csv_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260631_lr003/results.csv",
        "train_data_dir": "F:/AI/fire_project/datasets/fire_yolo_seed20260631",
        "data_yaml_path": "F:/AI/fire_project/datasets/fire_yolo_seed20260631/data.yaml",
        "split_summary_path": "F:/AI/fire_project/datasets/fire_yolo_seed20260631/split_summary.json",
        "purpose": "sub-model for fusion6nano (0.2) + risk_aware_individual (0.60) + seed31_solo single",
    },
    {
        "name": "yolo11n_img640_seed20260701_lr003",
        "weights_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260701_lr003/weights/best.pt",
        "args_yaml_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260701_lr003/args.yaml",
        "results_csv_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260701_lr003/results.csv",
        "train_data_dir": "F:/AI/fire_project/datasets/fire_yolo_seed20260701",
        "data_yaml_path": "F:/AI/fire_project/datasets/fire_yolo_seed20260701/data.yaml",
        "split_summary_path": "F:/AI/fire_project/datasets/fire_yolo_seed20260701/split_summary.json",
        "purpose": "sub-model for risk_aware_individual_conf014 ensemble (weight 0.05)",
    },
    {
        "name": "yolo11n_img640_seed20260702_lr003",
        "weights_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260702_lr003/weights/best.pt",
        "args_yaml_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260702_lr003/args.yaml",
        "results_csv_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260702_lr003/results.csv",
        "train_data_dir": "F:/AI/fire_project/datasets/fire_yolo_seed20260702",
        "data_yaml_path": "F:/AI/fire_project/datasets/fire_yolo_seed20260702/data.yaml",
        "split_summary_path": "F:/AI/fire_project/datasets/fire_yolo_seed20260702/split_summary.json",
        "purpose": "sub-model for risk_aware_individual_conf014 ensemble (weight 0.20)",
    },
    {
        "name": "yolo11n_img640_seed20260704_lr003",
        "weights_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260704_lr003/weights/best.pt",
        "args_yaml_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260704_lr003/args.yaml",
        "results_csv_path": "F:/AI/fire_project/runs/yolo11n_img640_seed20260704_lr003/results.csv",
        "train_data_dir": "F:/AI/fire_project/datasets/fire_yolo_seed20260704",
        "data_yaml_path": "F:/AI/fire_project/datasets/fire_yolo_seed20260704/data.yaml",
        "split_summary_path": "F:/AI/fire_project/datasets/fire_yolo_seed20260704/split_summary.json",
        "purpose": "sub-model for risk_aware_individual_conf014 ensemble (weight 0.15)",
    },
]

# Below hashes captured on 2026-07-21 by `scripts/repro_check_yolo.py --record`.
# To refresh after a re-train, re-run the script with --record.
EXPECTED_SHA = {
    # ---- 7 best.pt ----
    "yolo11n_baseline_seed20260626/weights/best.pt":           "c226a5ceec690133ac6c61a9dbdb3ad64aa64fd604301043c524ff4f98501faf",
    "yolo11n_img640_seed20260628_lr003/weights/best.pt":       "78de3d62e89ef1689ee0f1f4a4cb5e873b3cd99e07ccecd1133936048598655f",
    "yolo11n_img640_seed20260630_lr003/weights/best.pt":       "930309367e8634739de9db11edc325def3dff83897a48cf2008aff50e3dee276",
    "yolo11n_img640_seed20260631_lr003/weights/best.pt":       "c43389bb6517a43b6c617e8f594bf1c1b088a5e79161a74bc32dc90fbcd07989",
    "yolo11n_img640_seed20260701_lr003/weights/best.pt":       "2c8b2b4674ffcbb0b26b4990feb9df07f7c9227c1e71ccab34431e284172be17",
    "yolo11n_img640_seed20260702_lr003/weights/best.pt":       "b0988af84c06bfa65ff08c63f79197766bded71951477f8b65f39d2701c7e975",
    "yolo11n_img640_seed20260704_lr003/weights/best.pt":       "b4cfefebeeef2576667fb00d015a1709b404894924c7f3043432ac8cf4b1120b",
    # ---- 7 args.yaml (proves Ultralytics CLI fingerprint) ----
    "yolo11n_baseline_seed20260626/args.yaml":                 "b9736ff89f8356d2785ca3cca8ffcb4e86cb41d87de8887b4d4cf8b8ab36eba9",
    "yolo11n_img640_seed20260628_lr003/args.yaml":             "c50721216a631a0cb167e15ac3a70e2660112e798417e789cc39a29795706a9b",
    "yolo11n_img640_seed20260630_lr003/args.yaml":             "ccd21165b8e481d6c04bcc4c6039999e3700a06ce3ac63637941c15ef1a69b7e",
    "yolo11n_img640_seed20260631_lr003/args.yaml":             "5abca304921c7b05366aa23043be444d75b44f4501e516340a18c3e6e0aa2383",
    "yolo11n_img640_seed20260701_lr003/args.yaml":             "3092e752df623454a25d15e41418ca97b292cd4548cbc8d496ef8ff0588ad869",
    "yolo11n_img640_seed20260702_lr003/args.yaml":             "5e60e41728340d1e83de288926eaf8ace415e3d240df343aedae039ee5d0b4a0",
    "yolo11n_img640_seed20260704_lr003/args.yaml":             "1ec6d42d4b598e4422ff27858405c8565bd50435d412a97173daf48f1a0beba5",
    # ---- 7 data.yaml (training data declaration hash) ----
    "fire_yolo/data.yaml":                                    "58705dcb9020a9ee6fd928747153c5b8d8bdc52947eb762e38df66f27cb10c6c",
    "fire_yolo_seed20260628/data.yaml":                       "767b370d75ca5a645908bafd70f88ce1471960b042917d81776a49b1450dee0e",
    "fire_yolo_seed20260630/data.yaml":                       "bb51de4db1f880f8cf45829da5b935d0b4fbb33be3b00dfec14a9aadf0535bde",
    "fire_yolo_seed20260631/data.yaml":                       "0de94245c9303fb10cceded7d3582169f5e40533baed4dde70a0ad9189a8c7b2",
    "fire_yolo_seed20260701/data.yaml":                       "62bbd4814bffe2794b7d0cfb3a70688e7f5feb9ea44d66cccebf159e036daf6a",
    "fire_yolo_seed20260702/data.yaml":                       "2bcf497545a489c63e99f8fdccf39cb0c6a07f8fc440e128dff6870feefb6fb6",
    "fire_yolo_seed20260704/data.yaml":                       "d782bec087f273029f1b4527aa52f98e68d95f1bd29dc0adc9f659268d6d196a",
    # ---- 7 split_summary.json (per-split file count proof) ----
    "fire_yolo/split_summary.json":                           "042475816aeb3f25b1c8487f123221811d9a449939d8498442eafa198d2a0a6a",
    "fire_yolo_seed20260628/split_summary.json":              "fb0b20eef9e2da60ee537e92be25279451b3f34533224fb18e7833dbc26c1847",
    "fire_yolo_seed20260630/split_summary.json":              "b1f30969e2147cd7adf62d948148d7ff1fd1cbc4b6cbf42d19e1006c4c2bb188",
    "fire_yolo_seed20260631/split_summary.json":              "4f18d428d02510a8f2bba193811bd39a6900ce12b92b0d6116990b8ea58d6d79",
    "fire_yolo_seed20260701/split_summary.json":              "9bb7b7989f10e515af574970fc75521843386083b0166aa61ef2e4b1b18c5b57",
    "fire_yolo_seed20260702/split_summary.json":              "391b2a3b2e588e6d3e5bfb68475538bf6413a9cc869d4018d046a78d5b528b4b",
    "fire_yolo_seed20260704/split_summary.json":              "990490c1534240d711f8af691b88bad35658264febdfee7468c947bfdedaf14a",
    # ---- 2026-07-26: B 层 6 个目标补登 (Step 1.5B) ----
    # 12 行新增，原 7 nano + 7 args + 7 data + 7 split_summary 4 段保持原值不变
    "yolo26n_img640_seed20260628_lr003/weights/best.pt":      "a1fbc095f14927b3fc74b56ede09cd2eb50455a1e5c9f27c721cc9f318b93db2",
    "yolo26n_img640_seed20260628_lr003/args.yaml":            "5f76d8f949f6615c7af981dcfa83ae37455a86849ffb5f21e9956e540d7544ba",
    "yolo11n_img768_seed20260626/weights/best.pt":            "c46ac319f1af40cf6e63604dc647dafab01bf3297b47c1453be0e78e5211a94c",
    "yolo11n_img768_seed20260626/args.yaml":                  "c793eb964192d440b1adefb5103629775f5350d9568e7efd6a2101c46d128644",
    "yolo11s_img640_seed20260626/weights/best.pt":            "733b41a0b32e41ee3d92c1846bcaade96e4068a51adb2a9acc8a58f79ea742bf",
    "yolo11s_img640_seed20260626/args.yaml":                  "5f0527be8e8aaaea933c6540265849f5cad1bb07cd9448ff066b0da6d5b28fad",
    "yolo11s_img768_seed20260626/weights/best.pt":            "faf37033d149a38f528b18d160e3734fa43d98e9aaedc57506d69d05acfc4c8e",
    "yolo11s_img768_seed20260626/args.yaml":                  "66ff9e6d3993deb221561a75adb4793918a2c1fac8f0c164d83dee2a84100184",
    "yolo11s_img896_seed20260628_batch4_overnight/weights/best.pt": "37c1472be45ecf810d507609eeb6fa4eadface9c99db6a5c717293e4e0803eea",
    "yolo11s_img896_seed20260628_batch4_overnight/args.yaml": "aaa410680f9e004107982d2ab622727b83957ad8602909a69950fcb114dd0532",
    "yolo11m_img640_seed20260628_batch4_overnight/weights/best.pt": "00af5cadee575cca82b14d064ef57448e1b9ce89ddbcd361e924342f278d5e57",
    "yolo11m_img640_seed20260628_batch4_overnight/args.yaml": "219f52ce837bde5f4e0fbf72edb1742b995f3e842dc1b164382e44f7b07510f9",
}

# Environment snapshot (2026-07-21 LOCAL Windows env, NOT the original
# training-time env). Used by repro_check_yolo.py --check-env to warn
# when the live env drifts from this snapshot. Original training-time
# env was not recorded in args.yaml.
ENV_SNAPSHOT = {
    "python_version": "3.11.0",
    "platform": "Windows-10-10.0.26200-SP0",
    "gpu_model": "NVIDIA GeForce RTX 4060 Laptop GPU",
    "gpu_memory_mib": "8187",  # from torch.cuda total_bytes // 1024**2; nvidia-smi rounds to 8188
    "gpu_compute_capability": "8.9",
    "gpu_driver": "610.47",
    "torch_version": "2.11.0+cu128",
    "torchvision_version": "0.26.0+cu128",
    "cuda_version": "12.8",
    "cudnn_version": "91900",
    "ultralytics_version": "8.4.78",
    "numpy_version": "2.4.4",
    "opencv_python_version": "4.13.0",  # cv2 module __version__ reports major.minor.micro
    "pillow_version": "12.2.0",
    "torch_deterministic": True,
    # See data/training/yolo_fire_yolo_seed20260626/environment.txt for full metadata
}
