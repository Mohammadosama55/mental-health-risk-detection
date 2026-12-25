# Dataset Report

- **Dataset Name:** Dreaddit (*Stress Analysis in Social Media*)
- **Source Loaded:** `andreagasparini/dreaddit` (Hugging Face Hub mirror)
- **Raw Counts:** `train = 2,838`, `test = 715`
- **Split Method:** `GroupShuffleSplit(group=post_id, val_size=0.15, seed=42)`

## Leakage Audit Results
| Audit Check | Count / Status |
| :--- | :--- |
| Empty texts removed (train / test) | `0 / 0` |
| Within-train normalized duplicates removed | `19` |
| Within-test normalized duplicates removed | `0` |
| Cross-split normalized text overlaps found | `3` |
| Cross-split `post_id` overlaps found | `0` |
| Overlapping rows removed from test | `3` |
| Zero post-split leakage verified | `True` |

## Final Partitions
- **Train (`train.csv`):** `2,403` samples (`1,154` No Stress / `1,249` Stress, `51.98%` stress rate, `1,980` unique `post_id`s, mean `85.80` words)
- **Validation (`val.csv`):** `416` samples (`183` No Stress / `233` Stress, `56.01%` stress rate, `350` unique `post_id`s, mean `85.30` words)
- **Test (`test.csv`):** `712` samples (`345` No Stress / `367` Stress, `51.54%` stress rate, `584` unique `post_id`s, mean `85.39` words)

## SHA-256 Checksums
- `raw_train`: `7609d91cd9ed8845f54d61d35e0445d83fb8ea7566531fb3503d4f226548c396`
- `raw_test`: `df64dd3506a00b684195dcac87410f7bf6bbb88186826c6b39b8015426019088`
- `train`: `6a3733a2d143f78129257cb6663b376ec6436cc372b3af7038fec71aceb582a9`
- `val`: `e062b724ba6a949e5c66743306b876969f86a03f1f3d5abfe76166b889d41fe3`
- `test`: `1133c35334d720c60958e8b7a85ba008e5b57a64c62addc4125a6f891c073f09`
