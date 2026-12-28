from src.hardware_report import compile_training_durations


def test_compile_training_durations_sums_epochs_and_seconds(tmp_path):
    e0 = tmp_path / "E0"
    e0.mkdir()
    (e0 / "history.csv").write_text(
        "epoch,train_loss,train_accuracy,val_loss,val_accuracy,backbone_lr,fc_lr,seconds\n"
        "1,2.0,0.4,1.5,0.5,0.0001,0.001,60.0\n"
        "2,1.5,0.6,1.3,0.6,0.0001,0.001,60.0\n"
    )
    hpo = tmp_path / "hpo" / "step1_baseline_lr1e-3"
    hpo.mkdir(parents=True)
    (hpo / "history.csv").write_text(
        "epoch,train_loss,train_accuracy,val_loss,val_accuracy,lr,epoch_time\n"
        "1,4.0,0.1,3.5,0.15,0.001,30.0\n"
    )

    rows = compile_training_durations(tmp_path)
    by_stage = {r["stage"]: r for r in rows}
    e0_row = by_stage["Faz 7 · E0 Teacher (ResNet34, seed=42)"]
    assert e0_row["runs"] == 1
    assert e0_row["total_epochs"] == 2
    assert e0_row["total_minutes"] == 2.0
    assert e0_row["avg_seconds_per_epoch"] == 60.0

    hpo_row = by_stage["Faz 17 · HPO (18 deneme × 10 epoch)"]
    assert hpo_row["runs"] == 1
    assert hpo_row["total_epochs"] == 1
    assert hpo_row["total_minutes"] == 0.5
