# Beyond Softmax Confidence: Do Alternative Reliability Measures Justify Their Cost in Wearable Human Activity Recognition?

![Overall architecture](overall.png)

This repository implements the backbone models and reliability measures presented in the paper "Beyond Softmax Confidence: Do Alternative Reliability Measures Justify Their Cost in Wearable Human Activity Recognition?"

## Paper Overview

**Abstract**: Wearable activity monitors can use predictive entropy to rank predictions by reliability without additional inference. We examined when alternative scores outperform entropy under sensor degradation and whether their gains persist at the required coverage, defined as the fraction of predictions retained. We compared six scores on identical predictions across five human activity recognition datasets, three classifier architectures, and 16 controlled sensor perturbations. A single-pass composite combined a normalized logit margin with temporal evidence. The full composite added augmentation consistency through three additional forward passes. For each perturbation, we averaged results across architectures. On UCI-HAR, PAMAP2, and WISDM, entropy achieved a lower mean area under the risk–coverage curve (AURC) than the full composite under all 16 perturbations. On MotionSense, mean AURC favored the full composite under scale drift and entropy under bias drift. On MHEALTH, the full composite achieved lower mean AURC under all 16 perturbations, yet entropy yielded higher mean accuracy at 95% coverage in every condition, by 0.73 percentage points on average. At 80% coverage, adding augmentation consistency increased mean accuracy across perturbations on all five datasets. Entropy still achieved higher mean accuracy than the full composite on every dataset at 80%, 90%, and 95% coverage. On a Raspberry Pi 4 using UCI-HAR, the full composite took 3.17–3.83 times as long as the single-pass composite. These results favor predictive entropy over the evaluated composite when accuracy at high coverage is the primary objective.

## Dataset

This repository does not include the datasets. Please download them from their official sources and configure the corresponding dataset paths before running the experiments.

* **UCI-HAR** dataset is available at https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
* **PAMAP2** dataset is available at https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring
* **MotionSense** dataset is available at https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset
* **WISDM** dataset is available at https://www.cis.fordham.edu/wisdm/dataset.php
* **MHEALTH** dataset is available at https://archive.ics.uci.edu/dataset/319/mhealth+dataset

## Codebase Overview

* `backbones/`: Implementations of the three HAR backbones. Each model takes an input of shape `[batch, channels, 128]` and returns the class logits and the 128-dimensional temporal features.
  * `cnn.py`: CNN with two 1D convolutional blocks (64 and 96 channels) followed by a 128-channel projection.
  * `bilstm.py`: Two-layer bidirectional LSTM with 64 hidden units per direction.
  * `transformer.py`: Two-layer pre-norm Transformer encoder with learned positional embeddings.
  * `head.py`: Temporal mean pooling and bias-free linear classifier shared by all backbones.
* `reliability/`: Implementations of the reliability scores compared in the paper. Higher scores indicate higher confidence in the prediction.
  * `output_scores.py`: Output-based scores, namely maximum softmax probability (MSP), predictive entropy, and normalized logit margin.
  * `temporal_evidence.py`: Temporal agreement (TA), temporal consistency (TC), and local certainty (LC) computed from a single forward pass.
  * `augmentation_consistency.py`: Augmentation consistency (AC) computed from three additional forward passes on transformed inputs.
  * `composite.py`: Single-pass composite (NA: Margin + TA + TC + LC) and full composite (Full: NA + AC).

## Citing this Repository

If you use this code in your research, please cite:

```bibtex
@misc{Lee2026Softmax,
  title  = {Beyond Softmax Confidence: Do Alternative Reliability Measures Justify Their Cost in Wearable Human Activity Recognition?},
  author = {Yeonseo Lee and Myung-Kyu Yi},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

## Contact

For questions or issues, please contact:

* Yeonseo Lee : dldustj0715@gachon.ac.kr
