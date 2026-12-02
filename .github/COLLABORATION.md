# GitHub 协作配置 / GitHub Collaboration

分支、提交和审核流程见 [CONTRIBUTING](../CONTRIBUTING.md)。

| 文件 | 作用 |
| --- | --- |
| [PULL_REQUEST_TEMPLATE.md](PULL_REQUEST_TEMPLATE.md) | 精简三部分模板：背景与改动、验证、兼容性与回退（正文单语即可） |
| [ISSUE_TEMPLATE/task.yml](ISSUE_TEMPLATE/task.yml) | 需要认领或协作的任务范围、依赖与验收 |
| [CODEOWNERS](CODEOWNERS) | 代码 owner 映射；指定账号须拥有相应仓库权限 |
| [workflows/cpu.yml](workflows/cpu.yml) | CPU 检查，稳定 job 名称为 `CPU contracts` |

## CPU CI

工作流由 `pull_request` 和 `main` 的 `push` 触发，运行 Ruff、CPU 测试与语法检查。使用 GitHub 托管 runner、Python 3.11；token 为 `contents: read`，checkout 不持久化凭据，不运行 GPU 任务或下载模型。

| Action | 固定提交 |
| --- | --- |
| [actions/checkout](https://github.com/actions/checkout) | `3d3c42e5aac5ba805825da76410c181273ba90b1` |
| [actions/setup-python](https://github.com/actions/setup-python) | `5fda3b95a4ea91299a34e894583c3862153e4b97` |

更新 action 版本时核对官方提交与 runner 兼容性，保持完整 SHA 固定（参考 [GitHub Actions 安全说明](https://docs.github.com/en/actions/reference/security/secure-use)）。

## 服务端设置 / Server settings

管理员在 GitHub 服务端配置并核对以下保护规则（仅报告实际确认启用的项）：

1. 默认目标分支为 `main`，修改通过 PR 进入；
2. 将 `CPU contracts` 设为必需状态检查；
3. 配置真实非作者 reviewer，讨论解决后允许合并；
4. 禁止对 `main` force push 和删除；
5. 保留 merge commit 方式，不默认启用 auto-merge。
