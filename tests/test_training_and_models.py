"""Smoke tests for model architectures, checkpoint loading, preprocessing, and training loop."""

import pandas as pd
from PIL import Image
import pytest
import torch

from src import config, evaluate, preprocess, train
from src.data_loaders import PageDataset, _page_collate_fn, build_group_splits
from src.model_page import PageModel, create_page_model
from src.screening_engine import DyslexiaScreeningEngine


def test_supported_architectures_and_feature_dims():
    convnext = create_page_model("convnext_tiny", pretrained=False, device=torch.device("cpu"), verbose=False)
    resnet = create_page_model("resnet50", pretrained=False, device=torch.device("cpu"), verbose=False)

    assert convnext.encoder.feature_dim == 768
    assert resnet.encoder.feature_dim == 2048

    page = torch.randn(1, *config.PAGE_SIZE)
    logit_c, attn_c = convnext(page)
    logit_r, attn_r = resnet(page)
    assert logit_c.shape == (1,)
    assert logit_r.shape == (1,)
    assert attn_c.sum().item() == pytest.approx(1.0, abs=1e-4)
    assert attn_r.sum().item() == pytest.approx(1.0, abs=1e-4)

    with pytest.raises(ValueError):
        create_page_model("efficientnet_v2_s", pretrained=False, device=torch.device("cpu"), verbose=False)


def test_checkpoint_loading_strict_and_fallback(tmp_path):
    # Save valid convnext_tiny fold0 checkpoint
    conv_model = create_page_model("convnext_tiny", pretrained=False, device=torch.device("cpu"), verbose=False)
    torch.save(conv_model.state_dict(), tmp_path / "convnext_fold0_best.pt")

    engine = DyslexiaScreeningEngine(
        backbone="convnext_tiny", checkpoint_dir=tmp_path, device=torch.device("cpu")
    )
    assert engine.backbone == "convnext_tiny"
    assert len(engine.page_ensemble) == 1

    # Corrupt/incompatible primary checkpoint must raise loudly rather than silently falling back
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    res_model = create_page_model("resnet50", pretrained=False, device=torch.device("cpu"), verbose=False)
    torch.save(res_model.state_dict(), bad_dir / "convnext_fold0_best.pt")
    with pytest.raises(RuntimeError, match="Failed to load convnext_tiny fold 0"):
        DyslexiaScreeningEngine(backbone="convnext_tiny", checkpoint_dir=bad_dir, device=torch.device("cpu"))

    # Fallback to resnet50 only when no convnext checkpoints exist
    fb_dir = tmp_path / "fallback"
    fb_dir.mkdir()
    torch.save(res_model.state_dict(), fb_dir / "page_fold0_best.pt")
    fb_engine = DyslexiaScreeningEngine(
        backbone="convnext_tiny", checkpoint_dir=fb_dir, device=torch.device("cpu")
    )
    assert fb_engine.backbone == "resnet50"
    assert len(fb_engine.page_ensemble) == 1


def test_five_fold_ensemble_prediction_gradcam_and_ig(tmp_path):
    conv_model = create_page_model("convnext_tiny", pretrained=False, device=torch.device("cpu"), verbose=False)
    state = conv_model.state_dict()
    for fold in range(config.K_FOLDS):
        torch.save(state, tmp_path / f"convnext_fold{fold}_best.pt")

    engine = DyslexiaScreeningEngine(
        backbone="convnext_tiny", checkpoint_dir=tmp_path, device=torch.device("cpu")
    )
    assert engine.backbone == "convnext_tiny"
    assert len(engine.page_ensemble) == 5

    sample = Image.new("RGB", (320, 240), "white")
    result = engine.predict_page(sample, compute_stroke_ig=True, max_crops=5)
    assert result["models_in_ensemble"] == 5
    assert len(result["per_fold_predictions"]) == 5
    assert 0.0 <= result["risk_score"] <= 1.0
    assert result["gradcam_target"] == "ensemble_mean"
    assert isinstance(result["gradcam_overlay"], Image.Image)
    assert isinstance(result["full_page_ig_overlay"], Image.Image)


def test_preprocessing_and_training_smoke(tmp_path):
    # Create 6 synthetic page images across 2 groups and 2 classes
    rows = []
    for i in range(6):
        img_path = tmp_path / f"sample_{i}.png"
        Image.new("RGB", (320, 240), color=(240, 240, 240) if i % 2 == 0 else (20, 20, 20)).save(img_path)
        rows.append({
            "dataset": "D2",
            "label": i % 2,
            "path": str(img_path),
            "group_proxy": f"writer_{i // 2}",
        })
    df = pd.DataFrame(rows)
    splits = build_group_splits(df, k=3)
    assert len(splits) == 3

    tensor = preprocess.preprocess_page(tmp_path / "sample_0.png", dataset_name="D2")
    assert tensor.shape == (1, *config.PAGE_SIZE)
    patches = preprocess.extract_patches(tensor)
    assert patches.shape[1:] == (1, config.PATCH_SIZE, config.PATCH_SIZE)

    ds = PageDataset(df, augment_flag=True)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False, collate_fn=_page_collate_fn)

    model = PageModel(backbone_name="convnext_tiny", pretrained=False)
    pos_w = train.compute_pos_weight(df["label"].values)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    loss = train.train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"))
    assert loss >= 0.0

    val_res = evaluate.evaluate_pages(model, loader, torch.device("cpu"))
    assert len(val_res["probabilities"]) == 6
    metrics = evaluate.compute_metrics(val_res["labels"], val_res["probabilities"])
    assert set(metrics.keys()) == {"accuracy", "sensitivity", "specificity", "roc_auc", "pr_auc"}
