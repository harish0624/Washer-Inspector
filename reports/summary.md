| split | model | images | accuracy | macro_f1_present_classes | classes_present |
| --- | --- | --- | --- | --- | --- |
| val | MobileNetV2 | 105 | 0.9905 | 0.9863 | dent_defect, dull_cutout_defect, dull_defect, non_defective |
| val | ResNet50 | 105 | 0.981 | 0.9802 | dent_defect, dull_cutout_defect, dull_defect, non_defective |
| val | EfficientNetB0 | 105 | 1.0 | 1.0 | dent_defect, dull_cutout_defect, dull_defect, non_defective |
| val | Ensemble | 105 | 0.9905 | 0.9863 | dent_defect, dull_cutout_defect, dull_defect, non_defective |
| test | MobileNetV2 | 54 | 1.0 | 1.0 | dent_defect, dull_cutout_defect, dull_defect, non_defective |
| test | ResNet50 | 54 | 1.0 | 1.0 | dent_defect, dull_cutout_defect, dull_defect, non_defective |
| test | EfficientNetB0 | 54 | 0.9815 | 0.9863 | dent_defect, dull_cutout_defect, dull_defect, non_defective |
| test | Ensemble | 54 | 1.0 | 1.0 | dent_defect, dull_cutout_defect, dull_defect, non_defective |

Metrics cover only classes present in each split. CutOut has no validation or test boxes, and source-name groups overlap across splits, so scores may overstate performance on new washers.
