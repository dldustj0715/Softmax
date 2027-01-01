# Beyond Softmax Confidence: Do Alternative Reliability Measures Justify Their Cost in Wearable Human Activity Recognition?

![Overall architecture](overall.png)

This repository implements the backbone models and reliability measures presented in the paper "Beyond Softmax Confidence: Do Alternative Reliability Measures Justify Their Cost in Wearable Human Activity Recognition?"

## Paper Overview

**Abstract**: We investigated whether repeating inference on transformed sensor windows helps a wearable activity monitor decide which predictions to retain under sensor degradation. We compared maximum softmax probability, predictive entropy, and two composite reliability scores across three architectures and four datasets. Each score ranked the same predictions within a given sensing condition and trained model. The single-pass composite combined a normalized logit margin with temporal evidence. The full composite also measured how much the class probabilities changed under three input transformations. We evaluated clean signals and 16 controlled perturbations. With equal weights for the perturbations, entropy ranked ahead of both composites in 11 of 12 comparisons across datasets and three measures of error detection and selective risk. The extra passes improved 10 of the 12 means without changing the composite’s rank relative to entropy. At 60% coverage on MotionSense, the full composite led entropy by 0.55 percentage points in mean accuracy, of which 0.22 points came from the extra passes. With equal weights for the four perturbation types, the full composite trailed entropy by 0.02 points. At 80%, 90%, and 95% coverage, entropy exceeded the full composite in mean accuracy on every dataset. At 90% and 95%, this held within each perturbation type. On a Raspberry Pi 4 with UCI-HAR, the full composite took 3.17–3.83 times as long as the single-pass composite. These results favor single-pass scoring when the monitor must retain most predictions.

## Dataset

This repository does not include the datasets. Please download them from their official sources and configure the corresponding dataset paths before running the experiments.

* **UCI-HAR** dataset is available at https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
* **PAMAP2** dataset is available at https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring
* **MotionSense** dataset is available at https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset
* **WISDM** dataset is available at https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset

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
