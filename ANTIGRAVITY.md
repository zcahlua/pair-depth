你是服务器上的 Antigravity。请在我已获授权的 lhu-supgpu02 上运行 Graph2Edits 的独立 PairDepth E1–E3 v1 离线诊断，依次完成合成控制、预检、64 条首分片试跑、独立核验、全量和最终复核。只在我把这份指令发到服务器会话并提供同版包后执行。此次授权仅覆盖下述现有资源内、不新增费用的离线计算、隔离结果写入和脱敏回传。不要提交额外队列任务或改动其他作业。

【边界】

- 已有环境 /home/chenrq/miniforge3/envs/gnn270。只运行包中的脚本，不安装或升级依赖，不修改全局环境。默认两路服务器 CPU 进程、每路 1 线程；资源受限可用 E123_JOBS=1。不要转到任何其他机器。
- 禁止训练、推理、模型导入、权重反序列化、全分数补采、访问 test 或 KGCL、重跑 P1–P7。只允许封存的 train 参考、valid 参考和 valid Bpub 自由搜索轨迹。程序会校验已有文件的哈希，静态读取固定头部中的词表字面量和索引；禁止 torch.load、pickle.load 或自行读取其他模型文件。
- 不修改、终止或覆盖 P1/P2/P3/P3_Audit/P7/T3/T4 及其他任务。只使用隔离的 PairDepth_E123_v1 输出。若已有同版本任务正在运行，只看进度，不重复启动。其他独立任务可按现有分配并行。遇到真实权限或资源不足，报告阻塞原因，不擅自扩大范围。

【安装与执行】

使用我上传的 PairDepth_E123_v1.zip。先逐字节核对 SHA-256。完整 ZIP 的预期值见随包单独提供的 SHA-256 文件或外部指令。里面的 e123.pyz 预期值为 989218cecb95d6ccbf8e24918a0022d0870aed8744e068327d3030fd3b46c125 。不下载数据集，不需要旧版代码包。选一个独立空目录解压，切勿把代码解压到私有结果目录 /home/data/lulei/graph2edit-theory1/theory_work/PairDepth_E123_v1 本身。先读 README.md 和 FIELDS.md，核对入口和范围。以下命令假设当前目录有上传的 ZIP，日志和包都留在服务器。

```bash
set -euo pipefail
umask 077
archive="$PWD/PairDepth_E123_v1.zip"
sha256sum --check --strict PairDepth_E123_v1.zip.sha256
stage="$(mktemp -d /home/data/lulei/graph2edit-theory1/PairDepth_E123_release.XXXXXXXX)"
unzip -q "$archive" -d "$stage"
cd "$stage/PairDepth_E123_v1"
sha256sum --check --strict SHA256SUMS
bash run.sh all
```

使用支持长时间运行的前台会话，逐阶段等待退出码并记录 UTC 起止时间。不要因预计耗时长就重新启动、缩减样本、转入未授权的后台或更改发布版。若会话中断，先核实已有进程和锁；确定已退出且仅属正常中断后，在同一解压目录执行 bash run.sh resume。完整块将自动校验复用。若命令中途报错，保留全部记录，不删除锁、不手改文件、不调宽验收条件。

【验收与结果】

1. 首先确认 SELF_CHECK_OK 与 countercheck PASS，预检通过。首块必须通过 PILOT_VERIFIED。首块历史锚点包括 64 条 valid、70 个参考键状态、2,083 个 FREE 父节点、4,812 对原生 S² 平局和既有 40 个 Top-1 命中。新 β 和三轮恢复没有预设数值。首块不是全量。
2. 训练和验证分开。ref_train 39,985 条，ref_valid 4,998 条，free_valid 4,998 条。最终必须有 VERIFIED_FULL、E123_COMPLETE、全部阶段退出码 0，且结果包及清单校验通过。统计 FREE 缺证、基线漏失、几何未知和被排除的重放帧。遇到摘要、分母、反应身份、原生标签、化学版本或数学断言不一致，立即停止受影响流程，报告阶段、退出码、BLOCKED 位置及已提交块数，不虚报完成。
3. 成功后只向我交付下列两个文件，附运行摘要。不要上传到其他服务或公开位置。

/home/data/lulei/graph2edit-theory1/theory_work/PairDepth_E123_v1/E123_RESULTS.zip
/home/data/lulei/graph2edit-theory1/theory_work/PairDepth_E123_v1/E123_RESULTS.zip.sha256

不要回传私有块、逐例图、反应 ID、分子、轨迹、原始日志、权重、词表或环境隐私。摘要按 train 参考、valid 参考、valid FREE 分开，列出 E1 各定理域的覆盖和完整元组核验，E2 同色分母与 depth3/depth_later/paid1/paid2，E3 参考同分限制及 FREE 各层未获证漏失和条件上界。空分母显示 NA，不能将条件上界解读为真实训练收益。完成后停止。
