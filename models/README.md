# Model artifacts

Model files are not included in this repository.

Generate them locally with:

```bash
python src/train_uci_har.py --download --out-dir outputs/uci_training
python src/convert_tflite.py --download --model outputs/uci_training/model_1dcnn_fp32.h5 --out-dir outputs/tflite
```

Generated `.h5`, `.hdf5`, `.tflite`, and `.npz` files should stay in ignored local output directories and should not be committed.
