# Bilby 参数估计

在服务器 single_event_v100 目录运行：

    python -m pip install bilby dynesty corner matplotlib
    python run_bilby_pe.py

需要已有 lalsuite、gwpy 和 GWF 读写后端。上传 run_bilby_pe.py 和修改后的 load_for_bilby.py 即可，无需重新生成数据。

配置全部在 run_bilby_pe.py 顶部，默认读取第一组 short_event。输出在 short_event/bilby_pe/，包括 Bilby 结果文件、采样检查点、posterior_samples.csv、posterior_summary.json（5%、50%、95%分位）、corner.png 和 corner.pdf，以及先验和运行设置。corner 中参考线是注入真值，图需要采样完成后生成。

当前是已知模拟注入的局部恢复实验：chirp_mass 为真值的 0.9–1.1 倍，mass_ratio 为 0.5–1.5 倍且不大于 1，距离为 0.25–4 倍，合并时间为真值 ±0.1 秒。天空位置、倾角、极化角和相位使用全角度范围。9 个非自旋参数都自由采样，自旋固定为生成时的零。质量为探测器系质量。此先验不是面向未知真实事件的盲搜先验，不能把局部恢复结果宣称为全局后验。

默认 Dynesty，NLIVE=500、DLOGZ=0.5、NPOOL=4。这是起始配置，需检查采样日志、有效样本与收敛情况。参数估计可能耗时较长，CPU 采样不使用 JAX GPU。重跑同一目录可从检查点恢复；更改先验、数据或其他设置时要换 OUTPUT_DIR。

短片段使用原来的频带、波形与 ASD。GWF 起始时间允许亚微秒舍入，随后统一为保存配置的采样网格。先验波形时长检查若失败，应增大 extract_event_segment.py 的 PADDING_SECONDS 后重新提取并重跑 PE（也可同步增加完整流水线的 SHORT_PADDING_SECONDS），而不是跳过检查。重新提取会备份旧 short_event。

16 秒片段的频谱分辨率、边缘窗函数与完整 2048 秒序列不同，不能保证后验与完整序列相同。输出的真值参考线用于检查恢复，不代表任何参数必然被精确测出。周期角度的数值分位区间仅供参考，需结合 corner 查看跨周期边界的分布。

开发环境只验证 Python 语法、先验构造与时长检查逻辑；没有实际执行 Bilby 采样，真实 API、运行时间和 corner 输出仍需服务器验证。
