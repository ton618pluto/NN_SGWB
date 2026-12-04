# 搜索降噪后 SNR 达到原始10倍的事件

**要运行：** 在 single_event_v100 目录执行：

    python search_snr_gain/run_search.py

不需要之前10×5的结果，不需要先运行 run_pipeline.py。参数均在 run_search.py 顶部修改。

**流程：** 独立采样种群超参数和候选事件，默认最多10组、每组测试10个可用事件。保持原有 GWFAST SNR ≤12 筛选规则，优先测试候选池中较响的事件。每次生成完整2048秒、2048Hz的 H1/L1 单事件＋原始强度噪声，输入模型；比较原始、噪声×0.1、模型降噪三种匹配滤波 SNR。

第一次同时满足 snr_original ≤ MAX_ORIGINAL_SNR（默认12）和 snr_model / snr_original ≥ REQUIRED_GAIN（默认10）时，立即停止后续事件的生成和模型推理，保存该事件，调用原有 plot_residual_gaussian.py 和 compare_noise_background.py。这里的原始SNR指最终共同频带中的匹配滤波SNR，与候选筛选时的GWFAST SNR ≤12 是两个独立条件。搜索前仍需计算当前候选池的 GWFAST SNR 排序。不运行参数估计、不画corner或波形图。

**结果位置：** 默认本文件夹 runs/gain10_search/ 下：

    search_results.csv               已测试事件及三种 SNR、提升倍数
    hit.json                         首个命中事件、参数及搜索 SNR
    selected_event/
      signal/                        选中事件的完整纯信号
      signal_plus_noise/             完整加噪数据
      short_event/                   原始短片段
      denoised_comparison/            搜索时的真实模型输出及相同短片段
      residual_gaussian/             高斯残差图和统计表
      noise_background/              纯噪声背景诊断图和统计表

**只看图：** residual_gaussian 中的 residual_gaussian_offsource.png（事件外残差）、residual_gaussian_event_window.png（事件内残差）、residual_amplitude_comparison.png（共同尺度的残差幅度）；noise_background 中的 background_histograms.png（背景与事件分数）、background_survival.png（背景尾部分布）。原有诊断同时保存PDF副本，不生成其他类型的图。

背景步骤会分别对完整纯噪声和完整加噪序列重新推理，用前段纯噪声重新估计PSD，所以这里的事件分数可能与 hit.json 的搜索分数不同；命中10倍不保证背景诊断中仍有10倍，也不保证事件更显著。模型残差是输出减去真实波形，含剩余噪声和信号恢复误差。仅挑高提升事件的结果不能代表总体检出率。

**找不到怎么办：** 达到事件数量上限仍未命中时，写入 no_hit.json，不画诊断图；改随机种子或搜索数量，并换新的 RUN_ROOT 后重试。

**要继续中断任务：** 保持参数不变再运行，默认跳过已记录的非命中事件。已保存 hit.json 时直接继续诊断，不再搜索。诊断完成后重复运行会提示已完成。改配置或模型时须换 RUN_ROOT。新目录内的不完整选中数据可在恢复过程中重写，不影响旧单事件或批量结果。

**上传与依赖：** 上传本 search_snr_gain 文件夹到服务器 single_event_v100 内。保留同级 batch_snr_10x10/run_batch_snrs.py（复用函数，不读取它的历史结果），父目录的 compare_event_snrs.py、compare_noise_background.py、plot_residual_gaussian.py、generate_single_event.py、denoiser_model.py；scripts 中保留两个采样脚本、utils.py、gwfast/、O4_mock.txt 和 best.pt（也可放项目根目录）。使用此前能生成数据、读写GWF和运行模型的环境。
