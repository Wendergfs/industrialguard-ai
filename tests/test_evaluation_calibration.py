import csv
import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

import industrialguard.evaluation.runner as runner_module
from industrialguard.data.calibration_contracts import (
    AuthorizedCalibrationSource,
    VerifiedCalibrationSample,
)
from industrialguard.data.governance import (
    dataset_content_fingerprint,
    manifest_fingerprint,
    split_fingerprint,
)
from industrialguard.data.governance_enforcement import authorize_execution
from industrialguard.data.governance_signatures import trust_registry_fingerprint
from industrialguard.data.validation_manifest import (
    ValidatedCalibrationInput,
    ValidationManifestDataset,
    ValidationManifestReport,
)
from industrialguard.evaluation.runner import bind_calibration_loader, evaluate_model
from industrialguard.models.base import AnomalyOutput
from tests.governance_fixtures import issue_synthetic_test_authorization
from tests.test_cli_governance_gate import create_synthetic_governance_files


def batch(scores, labels, sample_ids):
    images = torch.tensor(scores, dtype=torch.float32).view(-1, 1, 1, 1)
    masks = torch.tensor(labels, dtype=torch.float32).view(-1, 1, 1, 1)
    return {
        "image": images,
        "mask": masks,
        "label": torch.tensor(labels, dtype=torch.long),
        "category": ["bracket_black"] * len(scores),
        "sample_id": sample_ids,
    }


class SingleBatchLoader:
    def __init__(self, value):
        self.value = value
        self.iterated = False

    def __iter__(self):
        self.iterated = True
        yield self.value


class ThresholdModel:
    def __init__(self):
        self.calls = 0

    def eval(self):
        return self

    def predict(self, images):
        self.calls += 1
        scores = images.flatten(start_dim=1).mean(dim=1)
        return AnomalyOutput(scores, images)

    def metadata(self):
        return {"model": "synthetic"}


class AuthorizedLoader:
    def __init__(self, dataset, value, *, collate_fn=None):
        self.dataset = dataset
        self.value = value
        self.collate_fn = collate_fn

    def __iter__(self):
        value = self.value
        yield self.collate_fn(value) if self.collate_fn is not None else value


class SyntheticEvaluationDataModule:
    dataset_name = "mpdd"
    categories = ("bracket_black",)
    batch_size = 1
    authorization = issue_synthetic_test_authorization()

    def __init__(self, test_batch):
        self.test_loader = SingleBatchLoader(test_batch)

    def test_dataloader(self):
        return self.test_loader


def authorized_calibration_loader(tmp_path: Path):
    """Build one real, validator-issued calibration capability and synthetic image."""
    paths = create_synthetic_governance_files(tmp_path / "governance")
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    calibration_row = next(
        row for row in manifest["records"] if row["role"] == "CALIBRATION"
    )
    image_path = tmp_path / "validation-root" / calibration_row["image_ref"]
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (12, 10), (80, 110, 140)).save(image_path)
    calibration_row["image_sha256"] = hashlib.sha256(
        image_path.read_bytes()
    ).hexdigest()
    manifest["dataset_fingerprint"] = dataset_content_fingerprint(manifest["records"])
    manifest["split_fingerprint"] = split_fingerprint(manifest["records"])
    manifest["manifest_fingerprint"] = manifest_fingerprint(manifest)
    paths["manifest"].write_text(json.dumps(manifest), encoding="utf-8")

    trust_roots = json.loads(paths["trust"].read_text(encoding="utf-8"))
    authorization = authorize_execution(
        paths["manifest"],
        paths["registry"],
        usage="calibration",
        categories=["bracket_black"],
        sample_ids=[calibration_row["sample_id"]],
        evidence_root=paths["registry"].parent / "evidence",
        trust_root_registry_path=paths["trust"],
        expected_trust_root_registry_sha256=trust_registry_fingerprint(trust_roots),
    )
    csv_path = tmp_path / "validation-root" / "calibration.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "sample_id",
                "dataset",
                "category",
                "label",
                "image_path",
                "mask_path",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": calibration_row["sample_id"],
                "dataset": "mpdd",
                "category": "bracket_black",
                "label": 0,
                "image_path": calibration_row["image_ref"],
                "mask_path": "",
            }
        )
    dataset = ValidationManifestDataset(
        csv_path,
        image_path.parent.parent,
        image_size=8,
        categories={"bracket_black"},
        authorization=authorization,
        require_anomalous_samples=False,
    )
    batch_value = {
        "image": torch.zeros(1, 3, 8, 8),
        "mask": torch.zeros(1, 1, 8, 8),
        "label": torch.zeros(1, dtype=torch.long),
        "category": ["bracket_black"],
        "dataset": ["mpdd"],
        "sample_id": [calibration_row["sample_id"]],
    }
    loader = AuthorizedLoader(dataset, batch_value)
    return loader, authorization, paths, batch_value


def authorized_calibration_source(tmp_path: Path):
    """Build a verified sample from a temporary synthetic manifest image."""
    loader, authorization, paths, _ = authorized_calibration_loader(tmp_path)
    dataset = loader.dataset
    record = dataset.records[0]
    image_ref = record.image_path.relative_to(dataset.root).as_posix()
    bound = authorization.authorized_record(
        category=record.category, image_ref=image_ref, usage_role="CALIBRATION"
    )
    stat = record.image_path.stat()
    identity = (
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
    )
    source_record = {
        "sample_id": record.sample_id,
        "dataset_id": record.dataset,
        "category": record.category,
        "role": "CALIBRATION",
        "governance_split": bound["split"],
        "source_split": "train",
        "label": 0,
        "archive_ref": image_ref,
        "inventory_ref": image_ref,
        "image_ref": image_ref,
        "image_sha256": record.image_sha256,
        "image_file_identity": identity,
        "mask_ref": None,
        "mask_sha256": None,
        "mask_file_identity": None,
    }
    source = AuthorizedCalibrationSource(
        authorization,
        dataset_id=record.dataset,
        category=record.category,
        records=[source_record],
        archive_fingerprint="a" * 64,
        inventory_fingerprint="b" * 64,
        transform_identity="c" * 64,
    )
    item = dataset[0]
    sample = VerifiedCalibrationSample(
        source,
        sample_id=record.sample_id,
        image_file_identity=identity,
        image_bytes_sha256=record.image_sha256,
        image_tensor=item["image"],
        mask_tensor=item["mask"],
    )
    return source, sample, authorization, paths


class SourceEvaluationDataModule(SyntheticEvaluationDataModule):
    def __init__(self, source, samples, test_batch):
        super().__init__(test_batch)
        self.dataset_name = source.dataset_id
        self.categories = (source.category,)
        self.calibration_authorization = source.authorization
        self.batch_size = 2
        self.source = source
        self.samples = list(samples)

    def iter_calibration_samples(self, source):
        assert source is self.source
        yield from self.samples


class SyntheticDataModule:
    dataset_name = "mpdd"
    authorization = issue_synthetic_test_authorization()

    def __init__(self, calibration_loader, test_batch):
        self.calibration_loader = calibration_loader
        self.test_loader = SingleBatchLoader(test_batch)

    def val_dataloader(self):
        raise AssertionError("Independent calibration loader should be used")

    def test_dataloader(self):
        assert self.calibration_loader.iterated, "test was opened before calibration"
        return self.test_loader


def test_f1_rejects_ordinary_loader_before_model_inference():
    calibration = SingleBatchLoader(
        batch(
            [0.1, 0.2, 0.8, 0.9],
            [0, 0, 1, 1],
            ["val-normal-1", "val-normal-2", "val-defect-1", "val-defect-2"],
        )
    )
    test = batch([0.05, 0.95], [0, 1], ["test-normal", "test-defect"])
    model = ThresholdModel()
    with pytest.raises(ValueError, match="only ValidatedCalibrationInput"):
        evaluate_model(
            model,
            SyntheticDataModule(calibration, test),
            calibration_loader=calibration,
            threshold_method="f1",
            device="cpu",
        )
    assert model.calls == 0


def test_direct_evaluation_runner_without_governance_context_is_rejected():
    calibration = SingleBatchLoader(batch([0.1], [0], ["normal"]))
    test = batch([0.2], [0], ["test"])
    data = SyntheticDataModule(calibration, test)
    data.authorization = None
    model = ThresholdModel()
    with pytest.raises(
        PermissionError, match="validator-issued governance authorization"
    ):
        evaluate_model(model, data, threshold_method="normal_quantile", device="cpu")
    assert model.calls == 0


def test_f1_rejects_missing_validated_input_before_model_inference():
    model = ThresholdModel()
    with pytest.raises(ValueError, match="ValidatedCalibrationInput"):
        evaluate_model(
            model,
            SyntheticDataModule(None, batch([0.2], [0], ["test"])),
            threshold_method="f1",
            device="cpu",
        )
    assert model.calls == 0


def test_superficially_forged_report_cannot_create_calibration_capability():
    report = ValidationManifestReport(
        manifest="manifest.csv",
        root=".",
        valid=True,
        structural_valid=True,
        validation_policy="supervised",
        provenance_sha256="0" * 64,
        records=[],
        errors=[],
        warnings=[],
        counts={},
        calibration_eligible=True,
        original_hashes_verified=True,
        archive_exclusion_verified=True,
        evidence_review_status="accepted",
        transformation_chain_verified=True,
    )
    with pytest.raises(TypeError, match="create_validated_calibration_input"):
        ValidatedCalibrationInput(report, 64, token=None)


def test_normal_threshold_selection_sees_validation_normals_only(monkeypatch):
    validation = SingleBatchLoader(
        batch([0.1, 0.2], [0, 0], ["train-normal-1", "train-normal-2"])
    )
    test = batch([0.3, 0.9], [0, 1], ["test-normal", "test-defect"])

    class DataModule:
        dataset_name = "mpdd"
        categories = ("bracket_black",)
        batch_size = 2
        authorization = issue_synthetic_test_authorization()

        def val_dataloader(self):
            return validation

        def test_dataloader(self):
            return SingleBatchLoader(test)

    selected_labels = []
    original_select_threshold = runner_module.select_threshold

    def capture(labels, scores, **kwargs):
        selected_labels.append(torch.as_tensor(labels).tolist())
        return original_select_threshold(labels, scores, **kwargs)

    monkeypatch.setattr(runner_module, "select_threshold", capture)
    result = evaluate_model(
        ThresholdModel(),
        DataModule(),
        threshold_method="normal_quantile",
        threshold_quantile=0.5,
        device="cpu",
    )
    assert selected_labels == [[0, 0], [0, 0]]
    assert result["thresholds_by_category"]["bracket_black"]["image"] == pytest.approx(
        0.15, abs=1e-7
    )


def test_test_labels_cannot_change_frozen_normal_threshold(monkeypatch):
    validation = SingleBatchLoader(
        batch([0.1, 0.2], [0, 0], ["validation-normal-a", "validation-normal-b"])
    )
    threshold_calls = []
    original = runner_module.select_threshold

    def track_threshold(labels, scores, **kwargs):
        threshold_calls.append((tuple(torch.as_tensor(labels).tolist()), tuple(scores)))
        return original(labels, scores, **kwargs)

    monkeypatch.setattr(runner_module, "select_threshold", track_threshold)
    thresholds = []
    for test_labels in ([0, 1], [1, 0]):
        test = batch([0.3, 0.9], test_labels, ["test-a", "test-b"])
        calls_before_evaluation = len(threshold_calls)

        class DataModule:
            dataset_name = "mpdd"
            categories = ("bracket_black",)
            batch_size = 2
            authorization = issue_synthetic_test_authorization()

            def val_dataloader(self):
                return validation

            def test_dataloader(
                self, test_batch=test, threshold_baseline=calls_before_evaluation
            ):
                assert len(threshold_calls) >= threshold_baseline + 2
                return SingleBatchLoader(test_batch)

        result = evaluate_model(
            ThresholdModel(),
            DataModule(),
            threshold_method="normal_quantile",
            threshold_quantile=0.5,
            device="cpu",
        )
        thresholds.append(result["thresholds_by_category"]["bracket_black"]["image"])
        validation.iterated = False
    assert thresholds == pytest.approx([0.15, 0.15], abs=1e-7)
    assert all(labels == (0, 0) for labels, _ in threshold_calls)


def test_diagnostic_summaries_do_not_change_synthetic_evaluation_metrics():
    validation = SingleBatchLoader(
        batch([0.1, 0.2], [0, 0], ["validation-a", "validation-b"])
    )
    test = batch([0.15, 0.8], [0, 1], ["test-normal", "test-anomaly"])

    class DiagnosticModel(ThresholdModel):
        diagnostics_enabled = True
        last_prediction_diagnostics = None

        def predict(self, images):
            output = super().predict(images)
            self.last_prediction_diagnostics = [
                {"image_score": float(value)} for value in output.image_score
            ]
            return output

    class DataModule:
        dataset_name = "mpdd"
        categories = ("bracket_black",)
        batch_size = 2
        authorization = issue_synthetic_test_authorization()

        def __init__(self):
            self.validation = SingleBatchLoader(validation.value)

        def val_dataloader(self):
            return self.validation

        def test_dataloader(self):
            assert self.validation.iterated
            return SingleBatchLoader(test)

    def evaluate(model):
        return evaluate_model(
            model,
            DataModule(),
            threshold_method="normal_quantile",
            threshold_quantile=0.5,
            device="cpu",
        )

    plain = evaluate(ThresholdModel())
    diagnostic = evaluate(DiagnosticModel())
    metric_keys = [
        key
        for key in plain["per_category"][0]
        if key not in {"per_image", "diagnostic_snapshot"}
    ]
    assert {key: plain["per_category"][0][key] for key in metric_keys} == {
        key: diagnostic["per_category"][0][key] for key in metric_keys
    }
    assert diagnostic["per_category"][0]["per_image"][0][
        "image_score"
    ] == pytest.approx(0.15)


def test_authorized_source_calibrates_normally(tmp_path):
    source, sample, _capability, _paths = authorized_calibration_source(tmp_path)
    result = evaluate_model(
        ThresholdModel(),
        SourceEvaluationDataModule(
            source,
            [sample],
            batch([0.1, 0.9], [0, 1], ["test-n", "test-a"]),
        ),
        calibration_source=source,
        threshold_quantile=0.5,
        device="cpu",
    )
    assert result["thresholds_by_category"]["bracket_black"]["image"] == pytest.approx(
        float(sample.image_tensor.mean()), abs=1e-6
    )


def test_calibration_loader_without_authorization_is_rejected_before_prediction(
    tmp_path,
):
    loader, _, _, _ = authorized_calibration_loader(tmp_path)
    model = ThresholdModel()
    with pytest.raises(PermissionError, match="Generic calibration DataLoaders"):
        evaluate_model(
            model,
            SyntheticEvaluationDataModule(
                batch([0.1, 0.9], [0, 1], ["test-n", "test-a"])
            ),
            calibration_loader=loader,
            device="cpu",
        )
    assert model.calls == 0


def test_legacy_loader_binding_is_rejected_even_with_a_capability(tmp_path):
    loader, _, _, _ = authorized_calibration_loader(tmp_path)
    with pytest.raises(PermissionError, match="no longer accepted"):
        bind_calibration_loader(loader, object(), categories={"bracket_black"})


def test_forged_loader_metadata_does_not_authorize_calibration(tmp_path):
    loader, _, _, _ = authorized_calibration_loader(tmp_path)
    loader.industrialguard_authorization = object()
    loader.industrialguard_split = "calibration"
    model = ThresholdModel()
    with pytest.raises(PermissionError, match="Generic calibration DataLoaders"):
        evaluate_model(
            model,
            SyntheticEvaluationDataModule(
                batch([0.1, 0.9], [0, 1], ["test-n", "test-a"])
            ),
            calibration_loader=loader,
            device="cpu",
        )
    assert model.calls == 0


def test_stale_calibration_authorization_is_rejected_before_prediction(tmp_path):
    source, sample, _capability, paths = authorized_calibration_source(tmp_path)
    paths["manifest"].write_text(
        paths["manifest"].read_text(encoding="utf-8") + " ", encoding="utf-8"
    )
    model = ThresholdModel()
    with pytest.raises(PermissionError, match="changed after authorization"):
        evaluate_model(
            model,
            SourceEvaluationDataModule(
                source,
                [sample],
                batch([0.1, 0.9], [0, 1], ["test-n", "test-a"]),
            ),
            calibration_source=source,
            device="cpu",
        )
    assert model.calls == 0


def test_non_normal_batch_is_rejected_before_model_prediction(tmp_path):
    source, sample, _, _ = authorized_calibration_source(tmp_path)
    object.__setattr__(sample, "label", 1)
    model = ThresholdModel()
    with pytest.raises(PermissionError, match="Consumed sample differs"):
        evaluate_model(
            model,
            SourceEvaluationDataModule(
                source, [sample], batch([0.1, 0.9], [0, 1], ["test-n", "test-a"])
            ),
            calibration_source=source,
            device="cpu",
        )
    assert model.calls == 0


def test_test_scope_capability_cannot_create_calibration_source(tmp_path):
    _loader, _, paths, _ = authorized_calibration_loader(tmp_path)
    trust_roots = json.loads(paths["trust"].read_text(encoding="utf-8"))
    test_capability = authorize_execution(
        paths["manifest"],
        paths["registry"],
        usage="benchmark",
        categories=["bracket_black"],
        sample_ids=["development-sample"],
        evidence_root=paths["registry"].parent / "evidence",
        trust_root_registry_path=paths["trust"],
        expected_trust_root_registry_sha256=trust_registry_fingerprint(trust_roots),
    )
    with pytest.raises(PermissionError, match="existing validated CALIBRATION"):
        AuthorizedCalibrationSource(
            test_capability,
            dataset_id="mpdd",
            category="bracket_black",
            records=[],
            archive_fingerprint="a" * 64,
            inventory_fingerprint="b" * 64,
            transform_identity="c" * 64,
        )


def test_threshold_selection_follows_authorization_and_calibration_batch_checks(
    tmp_path, monkeypatch
):
    source, sample, _capability, _ = authorized_calibration_source(tmp_path)
    events = []
    original_threshold = runner_module.select_threshold

    original_verify = type(sample).verify_tensors

    def verify_tensors(self, image, mask):
        events.append("tensor_verified")
        return original_verify(self, image, mask)

    def select_threshold(labels, scores, **kwargs):
        assert "tensor_verified" in events
        assert "calibration_prediction" in events
        events.append("threshold")
        return original_threshold(labels, scores, **kwargs)

    class OrderedModel(ThresholdModel):
        def predict(self, images):
            events.append("calibration_prediction")
            return super().predict(images)

    monkeypatch.setattr(type(sample), "verify_tensors", verify_tensors)
    monkeypatch.setattr(runner_module, "select_threshold", select_threshold)
    data_module = SourceEvaluationDataModule(
        source, [sample], batch([0.1, 0.9], [0, 1], ["test-n", "test-a"])
    )
    evaluate_model(
        OrderedModel(),
        data_module,
        calibration_source=source,
        threshold_quantile=0.5,
        device="cpu",
    )
    assert events.index("tensor_verified") < events.index("calibration_prediction")
    assert events.index("calibration_prediction") < events.index("threshold")


def test_loader_metadata_is_not_a_calibration_proof(tmp_path):
    loader, _capability, _paths, _ = authorized_calibration_loader(tmp_path)
    loader.industrialguard_authorization = loader.dataset.authorization
    loader.industrialguard_split = "calibration"
    with pytest.raises(PermissionError, match="no longer accepted"):
        bind_calibration_loader(
            loader,
            loader.dataset.authorization,
            categories={"bracket_black"},
        )


@pytest.mark.parametrize("tensor_field", ["_image", "_mask"])
def test_substituted_verified_tensor_is_rejected_before_prediction(
    tmp_path, monkeypatch, tensor_field
):
    source, sample, _, _ = authorized_calibration_source(tmp_path)
    replacement = (
        torch.zeros_like(sample._image)
        if tensor_field == "_image"
        else torch.ones_like(sample._mask)
    )
    object.__setattr__(sample, tensor_field, replacement)
    model = ThresholdModel()
    monkeypatch.setattr(
        runner_module,
        "select_threshold",
        lambda *args, **kwargs: pytest.fail(
            "threshold selected after integrity failure"
        ),
    )
    with pytest.raises(ValueError, match="Stored calibration tensor contents changed"):
        evaluate_model(
            model,
            SourceEvaluationDataModule(source, [sample], batch([0.2], [0], ["test-n"])),
            calibration_source=source,
            device="cpu",
        )
    assert model.calls == 0


@pytest.mark.parametrize(
    ("samples", "error", "expected_calls"),
    [([], "omitted", 0)],
)
def test_missing_calibration_ids_block_threshold_selection(
    tmp_path, monkeypatch, samples, error, expected_calls
):
    source, _sample, _, _ = authorized_calibration_source(tmp_path)
    model = ThresholdModel()
    monkeypatch.setattr(
        runner_module,
        "select_threshold",
        lambda *args, **kwargs: pytest.fail(
            "threshold selected after incomplete stream"
        ),
    )
    with pytest.raises(PermissionError, match=error):
        evaluate_model(
            model,
            SourceEvaluationDataModule(source, samples, batch([0.2], [0], ["test-n"])),
            calibration_source=source,
            device="cpu",
        )
    assert model.calls == expected_calls


def test_duplicate_calibration_id_blocks_threshold_after_prior_prediction(
    tmp_path, monkeypatch
):
    source, sample, _, _ = authorized_calibration_source(tmp_path)
    model = ThresholdModel()
    monkeypatch.setattr(
        runner_module,
        "select_threshold",
        lambda *args, **kwargs: pytest.fail("threshold selected after duplicate ID"),
    )
    with pytest.raises(PermissionError, match="extra or duplicate"):
        evaluate_model(
            model,
            SourceEvaluationDataModule(
                source, [sample, sample], batch([0.2], [0], ["test-n"])
            ),
            calibration_source=source,
            device="cpu",
        )
    assert model.calls == 0


def test_extra_calibration_id_is_rejected_before_prediction(tmp_path, monkeypatch):
    source, sample, _, _ = authorized_calibration_source(tmp_path)
    object.__setattr__(sample, "sample_id", "unauthorized-extra")
    model = ThresholdModel()
    monkeypatch.setattr(
        runner_module,
        "select_threshold",
        lambda *args, **kwargs: pytest.fail("threshold selected after extra ID"),
    )
    with pytest.raises(PermissionError, match="extra or duplicate"):
        evaluate_model(
            model,
            SourceEvaluationDataModule(source, [sample], batch([0.2], [0], ["test-n"])),
            calibration_source=source,
            device="cpu",
        )
    assert model.calls == 0


def test_replacing_datamodule_capability_rejects_source_before_prediction(tmp_path):
    source, sample, _, _ = authorized_calibration_source(tmp_path)
    data_module = SourceEvaluationDataModule(
        source, [sample], batch([0.2], [0], ["test-n"])
    )
    data_module.calibration_authorization = object()
    model = ThresholdModel()
    with pytest.raises(PermissionError, match="capability scope"):
        evaluate_model(
            model,
            data_module,
            calibration_source=source,
            device="cpu",
        )
    assert model.calls == 0


def test_model_in_place_input_mutation_discards_prediction_and_threshold(
    tmp_path, monkeypatch
):
    source, sample, _, _ = authorized_calibration_source(tmp_path)

    class MutatingModel(ThresholdModel):
        def predict(self, images):
            output = super().predict(images)
            images.add_(1)
            return output

    monkeypatch.setattr(
        runner_module,
        "select_threshold",
        lambda *args, **kwargs: pytest.fail("threshold selected after input mutation"),
    )
    model = MutatingModel()
    with pytest.raises(ValueError, match="Consumed calibration tensors differ"):
        evaluate_model(
            model,
            SourceEvaluationDataModule(source, [sample], batch([0.2], [0], ["test-n"])),
            calibration_source=source,
            device="cpu",
        )
    assert model.calls == 1
