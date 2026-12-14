| split   | model          |   images |   accuracy |   macro_f1 |   defect_recall |   defect_precision |
|:--------|:---------------|---------:|-----------:|-----------:|----------------:|-------------------:|
| val     | MobileNetV2    |      171 |      0.661 |      0.537 |           0.702 |              0.988 |
| val     | ResNet50       |      171 |      0.661 |      0.529 |           0.632 |              1     |
| val     | EfficientNetB0 |      171 |      0.667 |      0.524 |           0.5   |              1     |
| val     | Ensemble       |      171 |      0.667 |      0.531 |           0.605 |              1     |
| test    | MobileNetV2    |      150 |      0.873 |      0.938 |           0.989 |              0.836 |
| test    | ResNet50       |      150 |      0.9   |      0.871 |           0.925 |              0.915 |
| test    | EfficientNetB0 |      150 |      0.867 |      0.824 |           0.86  |              0.92  |
| test    | Ensemble       |      150 |      0.907 |      0.924 |           0.946 |              0.907 |