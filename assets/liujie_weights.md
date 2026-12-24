# 权重与版本 · 刘杰

## Git 外置的 5 个增量文件

四个食材识别模型文件和一个创新二区间模型文件均需按原路径保留。从组内 FoodLens_刘杰_仅增量权重_5件.zip 按目录解压到仓库根目录。使用旧增量包时只提取下表五项，避免覆盖仓库新版源码。恢复后执行 python assets/verify_liujie.py --bundle。不要强制提交模型权重。统计评测可直接使用保存结果，创新二的完整复核需要其 head.npz。

| 相对仓库根目录的路径 | 字节 |
|---|---:|
| experiments/nutrition_challenge/innovation2/head.npz | 142624 |
| task2/nutrition/ingredient_fine/head.npz | 69441054 |
| task2/nutrition/ingredient_local/balanced.pt | 3886752 |
| task2/nutrition/ingredient_plus/head.npz | 16450059 |
| task2/nutrition/ingredient_spatial/smooth.pt | 4235502 |

## 需从原包恢复的 4 个文件

这些大文件未在本增量中重复附送。任务二只需第一项，使用 FoodLens_Task2_1109_最终交付_v3训练完成.zip 中完整提交包目录下的同名文件，也可从 Task2_B_细节融合版.zip 取得。极限挑战使用后三项，来源为 FoodLens_刘杰_极限挑战_正式提交.zip。复制时去掉原包外层路径，只放在下表指定位置，勿覆盖仓库源码。

| 相对仓库根目录的路径 | 字节 |
|---|---:|
| task2/nutrition/checkpoints_lora_mt_normalized/best_model.pt | 353212653 |
| experiments/nutrition_challenge/checkpoints/best_model.pt | 44797240 |
| experiments/nutrition_challenge/checkpoints_lora_mt/best_model.pt | 353212525 |
| experiments/nutrition_challenge/clip_model/pytorch_model.bin | 605247071 |

文件校验值见 [SHA-256 清单](liujie_delta.json)。恢复全部九个文件后在仓库根目录执行 python assets/verify_liujie.py --rgb 检查摘要。项目原有 [挑战权重说明](../experiments/nutrition_challenge/external_weights.json) 仍然适用。
