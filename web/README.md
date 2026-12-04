# FoodLens 统一 Web 工作台

本地浏览器界面，统一图片输入、英文描述、Task2营养JSON、营养预测区间和结果导出。后端是真实模型推理，不使用mock或缓存成绩替代。模型代码和预测策略未改动。

## 启动

在仓库根目录：

```powershell
python -m pip install Pillow
Copy-Item web/config.example.json web/config.local.json
# 编辑config.local.json，填写真实模型与权重位置
python web/server.py
```

打开 http://127.0.0.1:8765 。也可双击本目录的“启动Web.cmd”。服务只绑定本机，适合课程演示；这次没有发布到公网。GitHub Pages只能提供静态文件，无法运行这里的Python/PyTorch后端。

服务器Python只需要Pillow。`config.local.json`可通过`python`指定另一个已安装模型依赖的Python解释器（绝对路径）；省略则使用服务器解释器。推理环境参考各模块requirements，已验证的兼容环境为Python3.11、torch2.5.1+cu124、torchvision0.20.1+cu124、transformers4.46.3和Pillow。`extra_python_paths`可选，用于本地已有依赖目录，不是下载入口。

## 配置模型

配置中的相对路径均相对于仓库根目录。配置本身不上传Git；不要在公开文件里记录个人机器路径或凭据。

- `captions`：每个模型的`source`是该模型源码目录，`checkpoint`是匹配词表与结构的权重。V4/SCST另需`backbone`（torchvision ViT-B/32 ImageNet权重）。V1与V3的原始构造器仍依赖本机torch缓存中的ResNet18预训练权重。
- `task2_root`：含A、normalized B与对应源码、ingredients.json及clip_model/config.json的原正式Task2目录。可使用仓库task2/nutrition并按原说明恢复权重。
- `challenge_root`：营养挑战完整原交付目录，或者恢复外置权重后的experiments/nutrition_challenge。所需文件与哈希见该模块external_weights.json。
- 缺少资源的模型显示“资源未配置”并禁用；“资源就绪”只代表已检查所需文件，不代替完整环境验收。

从已有材料配置时可以指向原交付目录，不必重复复制大权重。完整图片数据不用于上传单图的答案检索；该页面只向模型传递本次上传图片。

## 版本身份

| 页面模型 | 实际身份 |
|---|---|
| V1 | 组长原始V1；不是四模型评价表里的重训消融V1 |
| V2 | 词表修复版；不是旧注意力V2 |
| V3 | layer4版本 |
| V4 | 原冻结ViT正式CE模型 |
| SCST | 11月27日验证选点检查点，不默认替代V4 |
| Task2 B | normalized权重，食材分类与回归后组装JSON |
| Omni CLIP | 历史B权重，配套Omni校准版本，与Task2 B不同 |
| 餐盘适配 | NutritionVerse适配头与其独立校准版本 |

每次返回任务、模型ID、设备、耗时、输入SHA256及`source=live_inference`。描述模型还返回检查点SHA256；区间结果保留原模型与校准版本。耗时包含独立进程启动与模型加载，不是预热后时延，不与原计时表直接比较。

## 行为和边界

支持图片上传/拖放、课程示例、模型和设备选择、真实结果展示、JSON导出。限制12MB与2000万像素；损坏图、缺权重、非法模型、GPU不可用和超时给出错误。单机只运行一个推理任务，其他并发请求返回忙碌。各请求使用独立子进程，避免旧模型相同模块名互相污染，同时释放GPU内存；代价是每次需要重新加载模型。

上传文件使用随机临时目录，完成后清理；文件名不参与预测或答案查找。仅开放界面、模型清单和推理接口，不提供任意本机文件访问或权重下载。并未开发公网登录、队列或多人服务。

Judge在线评分、注意力在线生成和CLIP候选重排序尚未接入本页面，原离线实验仍保留在仓库。页面不为缺少真实标签的新图生成“准确率”。逐字段90%是校准目标，不是所有新图的保证；餐盘模型在CPU环境的数值差异见挑战复核记录。

## 实现

`server.py`提供本地HTTP API，`worker.py`负责隔离加载旧模型，`index.html`是无构建依赖的响应式页面。验收记录见verification.json，浏览器课程示例的描述、Task2 B和区间推理及JSON导出均已验证；操作系统文件选择器的自动化未完成，这一限制与HTTP上传测试分开记录。

## 中期离线评测案例

点击页面右上角「评测案例」，可展示真人复核、重排序、营养点值与独立校准区间。也可直接打开 evaluation.html 查看离线快照。更多实验口径见[中期评测阶段收尾](../evaluation/task1_stage2/human_review/README.md)。
