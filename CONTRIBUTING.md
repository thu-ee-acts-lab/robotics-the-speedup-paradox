# 贡献指南 / Contributing

代码、配置和文档都在主题分支上修改，再通过 PR 合入 `main`。提交与 PR 标题使用中英文，维护者审核后默认以 merge commit 合并。

## 1. 明确范围 / Define the change

一个 PR 解决一个可独立审阅的问题，注明 `static/<case>`、`dynamic/<case>` 或 `shared`。小改动直接在 PR 中说明；跨模块或多人任务使用 [任务表单](.github/ISSUE_TEMPLATE/task.yml) 记录负责人、依赖和验收，未确定的角色写“待认领”。无需为每个任务单独提交规划文档。

## 2. 分支与提交 / Branches and commits

从最新 `origin/main` 创建主题分支（前缀 `feat/`、`fix/`、`docs/`、`refactor/`、`perf/` 或 `chore/`）。保留工作区已有改动，不重写他人提交；多任务使用独立分支或 worktree。

```bash
git fetch origin
git switch -c docs/environment-guide origin/main
# Edit only the files in scope.
git diff --check
git add -- README.md docs/environment_setup.md
git commit -m "docs: 完善环境说明 / clarify environment setup"
git push -u origin HEAD
```

提交标题使用 `type: 中文摘要 / English summary`（可加 scope，如 `fix(robocasa): 修复初态读取 / fix initial-state loading`）。按逻辑变化提交，保留已有历史。

**依赖 PR**：以前置分支为 base 并注明依赖；前置 PR 合并后调整 base 到 `main` 并复核 diff。功能实现与文档更新按实际范围分开发 PR。

## 3. 创建 PR / Open a pull request

使用 [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md)，正文用中文或英文均可（大型或发布 PR 再补双语），包含三部分：

| 部分 / Section | 要说明的内容 / Content |
| --- | --- |
| 背景与改动 / Context & Changes | 具体问题、关键改动、默认行为及依赖 |
| 验证 / Validation | 实际命令、结果、未验证范围 |
| 兼容性与回退 / Impact & Rollback | 兼容性勾选；有破坏性变更时说明影响与回退方式 |

小改动每节一句话即可；验收期间使用 Draft，完成后请求 review。可使用 GitHub 网页或 CLI：

```bash
mkdir -p .local
cp -n .github/PULL_REQUEST_TEMPLATE.md .local/pr-body.md
gh pr create --draft --base main \
  --title "docs: 完善环境说明 / clarify environment setup" \
  --body-file .local/pr-body.md
```

推送修复后更新验证说明，CI 与审阅均对应当前 commit。认证受阻时保留分支、base 和 PR 正文，并报告实际提交状态。

### 文档写作 / Documentation writing

面向首次使用者：先说明能力，再给安装和运行命令，最后解释输出与常见问题。**一个概念只写一次，其他页面用链接引用**；仅根目录 `README` 及面向用户的实操指南维护中英双语，准确保留支持范围、实测结果和许可信息。写作参考 [anti-defensive-writing](https://github.com/Adkid-Zephyr/anti-defensive-writing-Skill)。

## 4. 与改动相称的验证 / Proportionate validation

| 改动 / Change | 验证 / Validation |
| --- | --- |
| 文档、模板、图稿 | 本地链接、命令参数、Mermaid 渲染及 `git diff --check`；不启动 GPU |
| Python 行为 | 相关行为与失败边界测试，再执行下方 CPU 检查 |
| 模型 / 控制协议 | CPU 检查 + 对应 GPU 闭环；记录初态、预算、成功与异常 |
| 数值 / 性能优化 | 匹配 baseline、输入、精度与设备；正确性及完整入口测量 |

行为改动提交前在仓库根目录运行：

```bash
python -m ruff check tools tests benchmarks src
python -m ruff format --check tools tests benchmarks src
python -m pytest -q
python -m compileall -q tools benchmarks src
```

开发环境见 [环境指南](docs/environment_setup.md)。公共 CI 使用托管 CPU runner，不下载模型、不接入实验室 GPU。视频或性能采集开销须与测量口径一并说明。

## 5. 审核与合并 / Review and merge

由真实非作者 reviewer 核对范围、diff、兼容性和证据；AI 自评不代替批准。检查通过且讨论解决后，维护者使用 **Create a merge commit** 合并（采用其他策略须在 PR 中说明）。

禁止直接提交/推送 `main`、本地 merge 后 push 或默认开启 auto-merge。用户明确授权合并某 PR 且规则满足时，代理可直接执行，不重复询问。服务端保护设置由维护者按 [.github 说明](.github/COLLABORATION.md) 核对，只报告实际确认的规则。

## 6. 文件与依赖边界 / Tracked files and dependencies

Git 只保留源码、必要配置、测试、稳定文档和小型合成样例；checkpoint、数据集、缓存、视频、日志、profile、个人笔记和临时 PR 正文留在被忽略的本地目录。公开文档不得引用本机家目录或未跟踪文件。

修改模拟器内部代码时，在独立 fork 提交最小改动并记录来源与许可，主仓 PR 固定可获取版本并说明跨仓依赖（见 [模拟器依赖协议](docs/protocols/simulator-dependencies.md) 与 [第三方来源](THIRD_PARTY_NOTICES.md)）。本项目自有代码采用 [MIT 许可证](LICENSE)，第三方源码与资产保留各自许可。
