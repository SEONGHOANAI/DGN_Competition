from deep_gen.bbox import bbox_bucket, compute_bbox_features, is_valid_bbox


def test_bbox_features_and_bucket() -> None:
    features = compute_bbox_features({"top": 0.0, "bottom": 0.65, "left": 0.337, "right": 0.7026})

    assert is_valid_bbox(features)
    assert round(features.area, 4) == 0.2376
    assert features.cropped_top
    assert bbox_bucket(features, grid_size=4).startswith("x2_y1_")

