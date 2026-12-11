# 模型和数据资源准备

[prepare_resources.py](prepare_resources.py) 为 `cosmos_libero`、`pi05_libero`、`cosmos_robocasa` 下载或复用本地模型与数据集资源，并直接输出可直接传给各 case 入口的命令行参数（`cli_flags`）。完整环境安装见 [环境指南](../docs/environment_setup.md)。

## 默认下载位置

| 资源 | 默认目录 |
| --- | --- |
| 模型、VAE、文本 tokenizer | `~/.cache/robotics/hub/models--ORG--REPO/snapshots/COMMIT/` |
| 可选训练/校准轨迹（`--with-dataset`） | `~/.cache/robotics/hub/datasets--ORG--REPO/snapshots/COMMIT/` |
| LIBERO mesh、texture、场景资产 | `~/.cache/libero/assets/` |
| 生成的 LIBERO 配置（可选 `--libero-root`） | `~/.cache/robotics/configs/CASE/config.yaml` |
| 资源清单报告 | `~/.cache/robotics/reports/CASE.resources.json` |

通过 `--root /data/robotics` 指定缓存根目录（默认 `~/.cache/robotics`）。RoboCasa 厨房资产按 [case 指南](../benchmarks/static/cosmos_robocasa/README.md) 单独准备。

## 使用示例

```bash
# 仅查看离线下载计划（纯标准库，不联网、不写文件）
python tools/prepare_resources.py --case cosmos_libero --dry-run
python tools/prepare_resources.py --case pi05_libero --dry-run

# 安装下载依赖
python -m pip install -r tools/requirements-download.txt

# 下载模型与默认资产（输出结果中的 cli_flags 可直接传给对应 benchmarks/static/<case>/run.sh）
python tools/prepare_resources.py --case cosmos_libero --root /data/robotics

# 复用已有本地目录（离线校验，不联网）
python tools/prepare_resources.py --case cosmos_libero \
  --reuse policy=/path/to/Cosmos-Policy-LIBERO-Predict2-2B \
  --reuse vae=/path/to/Cosmos-Predict2-2B-Video2World \
  --reuse libero-assets="$HOME/.cache/libero/assets"
```

- `--with-dataset`：可选下载训练/校准轨迹数据集（闭环评估不需要）。
- `--revision NAME=COMMIT`：覆盖默认锁定的 Hub commit。
- `--libero-root PATH`：指向已安装的 `libero/libero` 目录，自动生成 `config.yaml` 并输出 `--libero-config-dir`。
- 若仓库需要访问授权（如 PaliGemma），先在 Hugging Face 页面接受协议并登录；在线下载前取消 `HF_HUB_OFFLINE=1`。
