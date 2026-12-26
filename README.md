# DL-Dynamic-Hybrid-Knowledge-Distillation

An experimental PyTorch study comparing **Response-Based**, **Feature-Based**, **Attention-Based**, **Fixed Hybrid**, and **Entropy-Driven Dynamic Hybrid Knowledge Distillation** from a **ResNet34 Teacher** (~21.3M params) to a **MobileNetV2 Student** (~2.35M params, ~89% parameter reduction / ~9.1x compression) on **CIFAR-100**, built for Apple Silicon (MPS).

## Research Question

> How can we transfer knowledge from a high-capacity Teacher CNN to a lightweight Student CNN more effectively, and does per-sample entropy-based dynamic weighting of Response, Feature, and Attention distillation signals outperform standalone and fixed-weight hybrid distillation?

## Experimental Roadmap

| Experiment | Model | Training Strategy | Status |
| :--- | :--- | :--- | :--- |
| **E0** | ResNet34 | Pretrained Teacher fine-tuning | Planned (Phase 5 & 7) |
| **E1** | MobileNetV2 | Supervised Baseline (CE only) | Planned (Phase 6 & 8) |
| **E2** | MobileNetV2 | Response-Based KD (KL Divergence + Temperature) | Planned (Phase 9) |
| **E3** | MobileNetV2 | Feature-Based KD (1×1 Adapters + Cosine Loss) | Planned (Phase 10) |
| **E4** | MobileNetV2 | Attention-Based KD (Spatial Attention Transfer) | Planned (Phase 11) |
| **E5** | MobileNetV2 | Fixed-Weight Hybrid KD | Planned (Phase 12) |
| **E6** | MobileNetV2 | Entropy-Driven Dynamic Hybrid KD | Planned (Phase 13) |

## Milestone Progress

- [x] **Phase 3 — Development Environment**: Python 3.12 (`arm64`) `.venv`, PyTorch + Apple MPS verification (`src/utils.py`), modular directory layout, experiment YAML configs (`E0`–`E6`), `.gitignore`, and pinned `requirements.txt`.
- [ ] **Phase 4 — CIFAR-100 Dataset Pipeline**: Next step.
- [ ] **Phase 5 — Teacher Model (ResNet34)**: Upcoming.

## Project Structure

```text
DL-Dynamic-Hybrid-Knowledge-Distillation/
├── configs/                 # Experiment YAML configs (E0–E6)
├── data/                    # Local CIFAR-100 cache (git-ignored)
├── src/
│   ├── utils.py             # Seed control & Apple MPS diagnostics
│   ├── models/              # Teacher, Student, Feature Adapters (Phase 5+)
│   └── losses/              # KD loss modules & dispatcher (Phase 9+)
├── checkpoints/             # Saved .pth weights (git-ignored)
├── experiments/             # Per-run logs & histories (git-ignored)
├── results/                 # Final summary tables & Grad-CAM figures
├── tests/                   # Automated verification tests
├── requirements.txt
└── README.md
```

## Quickstart (Phase 3)

```bash
# Activate environment
source .venv/bin/activate

# Verify Apple Silicon MPS GPU
python -m src.utils
```
