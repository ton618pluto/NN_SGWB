# 10组超参数 × 每组10个事件

**要运行整个批量测试：** 在本文件夹运行：

    python run_batch_snrs.py

不需要先跑原来的 run_pipeline.py，也不运行 Bilby 参数估计。所有参数在 run_batch_snrs.py 顶部修改，原来的脚本和结果保持原样。

**要看结果：** 打开 runs/v100_10x10/snr_results.csv。

| 列 | 含义 |
| --- | --- |
| population / event_rank | 第几组超参数、该组第几个选中事件（组编号从0开始） |
| snr_original | 原始信号加噪声的网络匹配滤波 SNR |
| snr_manual | 保持信号不变、噪声振幅乘0.1后的 SNR |
| snr_model | 完整2048秒信号加噪声输入模型后的 SNR |
| model_over_original | 模型 SNR / 原始 SNR，大于1表示本次 SNR 提高 |
| manual_over_original | 手动降噪 SNR / 原始 SNR |
| selection_snr_gwfast | 挑选事件用的 GWFAST SNR，与前三列频段及定义不同 |

**要看整体统计：** 打开同目录的 summary.json，包含完成数量、模型 SNR 增加的事件数及 SNR 比值中位数。只有完成100个事件时 complete 才为 true。每个事件完成后立即更新总表。

**要继续中断的计算：** 保持配置不变，重新运行同一个命令。默认 RESUME=True，读取每个事件的 result.json，跳过已完成事件。改变配置、模型或 ASD 时必须换一个 RUN_ROOT。

**要重新采一批：** 修改 HYPER_SEED、CBC_SEED、NOISE_SEED 并换 RUN_ROOT。只想改变噪声时改 NOISE_SEED，并换 RUN_ROOT。

**抽样规则：** 先用 LHS 生成10组种群超参数；每组采样候选事件，按 GWFAST SNR ≤12 降序，选10个能完整生成的事件。每个2048秒输入只有一个事件，各事件使用独立随机种子的 H1/L1 噪声。若本组候选不足10个，保持该组超参数不变补采候选池，再在累计候选中排序；达到 MAX_CANDIDATE_POOLS 仍不足会明确报错。参数来自同一组分布，不表示该组10个事件的质量和距离完全相同。

**计算口径：** 三种结果使用同一纯信号模板、同一事件附近 ±0.1秒搜索窗和共同频带（当前模型20–512Hz）。使用各自事件外噪声估计的 Welch PSD，在同一时移合并 H1/L1。手动降噪是 h+0.1n；模型处理的是 h+n，没有人为加回信号。SNR 比值不一定精确等于10，因为这里测量的是含随机噪声的滤波峰值。筛选 GWFAST 通常使用10–1024Hz。与此前 compare_event_snrs.py 的口径一致，不与背景脚本重新估计 PSD 后的数值混用。

**文件准备 / 上传：** 上传整个 batch_snr_10x10 文件夹，放在服务器已有 single_event_v100 里面。需保留其父目录中的 compare_event_snrs.py、compare_noise_background.py、generate_single_event.py、denoiser_model.py；再上一级保留 draw_hyperparameters_LHS_v7.py、draw_CBC_params_diff_seconds_no_snr_cut.py、utils.py、gwfast/、O4_mock.txt 和 best.pt。使用此前能完成生成和模型推理的服务器环境（Bilby、LALSimulation、PyTorch、GWFAST及其依赖）。本批量流程不读写 GWF，不需要先生成旧的单事件目录。

**存储 / 耗时：** 默认只保存候选参数、配置、事件参数和统计表，不保存100套完整时间序列。模型只加载一次，每个事件仍需完整2048秒推理，共100次；运行时间取决于服务器。需要完整数组时先设 SAVE_FULL_ARRAYS=True，磁盘占用会显著增加。

这是筛选事件后的 SNR 对比，不是随机事件总体检出率测试，也没有运行纯噪声背景校准。
