from PIL import Image
import torch

from demo import DemoEngine, preprocess_pil_image
from src.models.student import StudentModel
from src.trainer import save_checkpoint


class _FakeTestDataset:
    def __init__(self) -> None:
        self.targets = [i % 4 for i in range(16)]
        self._images = [
            Image.new("RGB", (32, 32), color=((i * 29) % 255, (i * 53) % 255, (i * 71) % 255))
            for i in range(16)
        ]

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, idx: int):
        return self._images[idx], self.targets[idx]


def test_preprocess_pil_image_produces_64x64_normalized_tensor():
    img = Image.new("RGB", (32, 32), color=(128, 64, 32))
    tensor, preview = preprocess_pil_image(img)
    assert tensor.shape == (3, 64, 64)
    assert tensor.dtype == torch.float32
    assert preview.shape == (64, 64, 3)


def test_demo_engine_gallery_and_live_sample_prediction(tmp_path):
    ckpt = tmp_path / "feature_seed123.pth"
    save_checkpoint(StudentModel(), ckpt)

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "gradcam_cases.csv").write_text(
        "category,test_index,true_class_id,true_class_name\n"
        "all_correct,0,0,class_0\n"
        "dynamic_wrong,5,1,class_1\n"
    )

    specs = (
        ("feature_best", "E3 Feature KD", "Student", "student", str(ckpt), True),
    )
    engine = DemoEngine(
        device=torch.device("cpu"),
        root=tmp_path,
        data_root=tmp_path / "no_data",
        model_specs=specs,
        test_dataset=_FakeTestDataset(),
    )

    curated = engine.get_gallery(kind="curated")
    assert curated["count"] == 2
    assert [it["test_index"] for it in curated["items"]] == [0, 5]
    assert curated["items"][0]["thumbnail_png"].startswith("data:image/png;base64,")

    rand_gal = engine.get_gallery(kind="random", count=12)
    assert rand_gal["count"] == 12
    assert len({it["test_index"] for it in rand_gal["items"]}) == 12

    cls_gal = engine.get_gallery(kind="class", class_id=2, count=12)
    assert cls_gal["count"] == 4
    assert all(it["class_id"] == 2 for it in cls_gal["items"])

    out = engine.predict_test_sample(test_index=0, mode="student_only", include_gradcam=True)
    assert out["test_index"] == 0
    assert out["true_class_id"] == 0
    assert len(out["results"]) == 1
    r = out["results"][0]
    assert len(r["top5"]) == 5
    assert r["inference_ms"] >= 0.0
    assert r["gradcam_png"].startswith("data:image/png;base64,")
