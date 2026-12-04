# 运行说明

先进入 single_event_v100 文件夹。所有参数在代码顶部修改，不需要命令行参数。

| 要干嘛 | 需运行 | 说明 |
| --- | --- | --- |
| 从头生成单事件和噪声数据 | python run_pipeline.py | 自动完成超参数采样、事件采样、噪声生成，选网络 SNR ≤ 12 中最大的可用事件，并保存完整 2048 秒序列及短片段 |
| 对原始数据做参数估计 | python run_bilby_pe.py | 使用原始 short_event 短片段，完成后保存后验和 corner 图 |
| 降噪并做参数估计 | python run_denoised_pe.py | 完整序列输入模型，再截取相同事件片段；默认接着做降噪后的参数估计 |
| 只做降噪，暂不做参数估计 | python run_denoised_pe.py | 先把顶部 RUN_PE 改为 False |
| 已有降噪数据，开始或继续参数估计 | python run_denoised_bilby_only.py | 读取已保存的降噪短片段，不重新推理模型 |
| 重画原始和降噪两组 corner 图 | python plot_paper_corner.py | 读取已有后验，一次分别输出两组 68%/95% 轮廓图，不重新采样 |
| 比较原始、1/10 噪声、模型降噪三种 SNR | python compare_event_snrs.py | 使用匹配滤波；已有降噪数据直接读取，没有则自动推理，不运行参数估计 |
| 画三种情况的残差高斯图 | python plot_residual_gaussian.py | 需已有完整降噪数据；输出高斯直方图、共同幅度对比图和统计表 |
| 画选中事件、加噪及模型降噪波形 | python plot_event_waveforms.py | 需已有完整降噪数据；输出 H1/L1 完整序列、短片段及共同频带放大图，不重新推理或采样 |
| 测10组超参数、每组10个事件的三种 SNR | python batch_snr_10x10/run_batch_snrs.py | 独立完成采样、生成和模型推理，不需要先跑原单事件流程；结果保存在批量文件夹内 |
| 独立寻找模型 SNR 提升至少10倍的事件并诊断 | python search_snr_gain/run_search.py | 原始匹配滤波 SNR ≤12 且提升≥10倍才命中并停止搜索，只画高斯残差和纯噪声背景诊断；不需要历史批量结果，详见 search_snr_gain/README.md |
| 比较事件相对纯噪声背景是否更突出 | python compare_noise_background.py | 已有 run_pipeline.py 的完整数据和 short_event 即可；对纯噪声及信号加噪声各做一次整段模型推理，不运行 PE |
| 重新提取事件短片段 | python extract_event_segment.py | 从完整序列提取，已有 short_event 自动备份；之后需相应更新降噪片段和参数估计 |

**从头执行的常用顺序：**

    python run_pipeline.py
    python run_bilby_pe.py
    python run_denoised_pe.py
    python plot_paper_corner.py
    python compare_event_snrs.py
    python plot_event_waveforms.py
    python plot_residual_gaussian.py

逐条执行，上一条成功后再运行下一条。已有结果的步骤直接跳过。

**要重新运行：**

- 从头生成：修改 run_pipeline.py 的 RUN_ROOT，使用不存在的新目录。
- 从头重新做原始 PE：修改 run_bilby_pe.py 的 OUTPUT_DIR，使用新目录。
- 从头重新做降噪 PE：修改 run_denoised_bilby_only.py 的 pe.OUTPUT_DIR，使用新目录。
- 恢复中断的 PE：保留原输出目录和设置，直接运行对应 PE 脚本，默认 RESUME=True。
- 换了数据目录：同步修改后续脚本顶部的 EVENT_DIR；换了 PE 输出目录：同步修改 plot_paper_corner.py 的 RESULT_DIRS。
- 降噪输出已存在：需继续 PE 时运行 run_denoised_bilby_only.py；需要重新推理时改用新的 OUTPUT_ROOT，并同步后续脚本的 DENOISED_ROOT。

**默认输出位置：**

    runs/v100_single_event/single_event/pop00000_noise00001/
      signal/                            完整纯信号
      signal_plus_noise/                 完整信号加噪声
      selected_event.json                事件参数和筛选 SNR
      event_snrs.csv                     候选事件 SNR 和排除原因
      short_event/bilby_pe_dynesty30/     原始短片段后验及 corner 图
      denoised_comparison/full_frame/     完整模型输出
      denoised_comparison/short_event/    降噪短片段
        bilby_pe_dynesty30/               降噪后验及 corner 图
      snr_comparison/                    三种匹配滤波 SNR
      residual_gaussian/                 残差图及统计表
      waveform_plots/                    纯信号、加噪及模型降噪波形 PNG
      noise_background/                  纯噪声背景图、事件分数及超过事件的窗口计数

**文件准备：** 从头生成还需要上一级 scripts 中的 draw_hyperparameters_LHS_v7.py、当前修改版 draw_CBC_params_diff_seconds_no_snr_cut.py、utils.py、gwfast/ 和 O4_mock.txt。降噪需要 scripts/best.pt，以及本文件夹的 denoiser_model.py 和 run_denoised_pe.py。保留服务器已配置好的科学计算环境。

**读结果时注意：** 筛选 SNR 用 GWFAST，默认 10–1024 Hz；三种匹配滤波 SNR 使用模型与数据的公共频带，当前为 20–512 Hz。采样率均保持 2048 Hz。噪声振幅乘 0.1 时信号不变。降噪后的滤波统计量尚未做检测显著性校准。高斯图各自标准化后会隐藏幅度差异，要结合 std / original 是否接近 0.1 判断噪声抑制程度。

**要做纯噪声背景诊断：** 直接运行 python compare_noise_background.py。不需要先跑 PE、残差图或 compare_event_snrs.py。需保留本目录的 compare_event_snrs.py、denoiser_model.py，以及上一级的 best.pt。参数在新脚本顶部修改。

输出 background_histograms.png/pdf、background_survival.png/pdf，以及 background_summary.csv/json、background_peaks.csv 和 background_statistics.npz。摘要中 background_ge_event / background_windows 是“背景窗口中有多少分数达到或超过事件”；同时给出相同背景比例下的阈值及事件是否超过阈值。背景图红线是事件，黑虚线是默认 95% 背景分位数。

新脚本用前段纯噪声估计每种情况的 PSD，用后段时间窗口评估背景，事件也用相同 PSD 重新算，因此事件 SNR 可能与旧脚本略有差别。原始噪声和 1/10 噪声经各自 PSD 归一化后，背景分数应基本相同，理想降噪的优势应体现在事件分数上。重复运行会更新 noise_background 下同名诊断结果。

这是单事件、单段噪声、固定模板的诊断；窗口及模型输出仍可能相关。不能据此给出年误报率或总体检出率，零个背景超过事件也不代表误报概率为零。

## 原有单事件流程：从参数采样到最终结果

以下是之前的单事件流程，命令均在 single_event_v100 文件夹执行。

**1. 要采样参数、生成数据并截取事件：运行 python run_pipeline.py。**

它自动完成以下过程，无需提前单独运行采样脚本：

- 调用 draw_hyperparameters_LHS_v7.py，采样种群超参数，控制质量、红移等分布。当前 NUM_POPULATIONS=1，即一组超参数。
- 调用 draw_CBC_params_diff_seconds_no_snr_cut.py，在本组超参数下采样2048秒内的候选事件。每个事件有自己的质量、距离、方向、合并时间等物理参数。
- 根据 O4_mock.txt 生成 H1/L1 原始强度的高斯噪声 n，没有预先缩小100倍或10倍。
- 用 GWFAST 计算候选事件的网络 SNR，选出 SNR ≤12 中最大的可用事件。
- 生成该事件的信号 h，与噪声叠加，保存2048秒纯信号及 h+n 的 GWF，同时保存真实事件参数、ASD和分析配置。每段数据只有一个事件。
- 自动调用 extract_event_segment.py，按物理波形时长和边缘余量截取短片段，保存到 short_event，供参数估计使用。

**截取片段里是否有其他事件：** 当前虽然采样了多个候选事件的参数，但只对最终选中的一个事件生成并注入波形。其他候选事件仅保留参数记录，没有叠加进时间序列；即使它们的合并时间接近，也不会影响这个片段。因此，当前 short_event 中只有选中的单个事件和高斯噪声，没有其他模拟事件信号。今天新增的 batch_snr_10x10 批量脚本同样逐个事件单独注入，每段输入只有一个事件。

extract_event_segment.py 本身只按时间范围裁剪，并不分离信号。如果以后改成把多个事件同时注入一段数据，落在截取范围内的其他事件也会被保留；重叠事件不会因裁剪而消失，需要额外处理或采用多事件模型。当前单事件参数估计的前提来自“只注入一个事件”，而不是裁剪能够排除其他事件。

当前随机种子固定，相同配置用于可重复采样。生成结果默认放在 runs/v100_single_event 下；重跑生成须使用新的 RUN_ROOT，并同步后续脚本的 EVENT_DIR。

**2. 要对原始数据做参数估计：运行 python run_bilby_pe.py。**

读取 short_event 的原始“单事件+噪声”短片段，用 Bilby/Dynesty 采样，保存后验和 corner 图。参数估计使用短片段，不使用整段2048秒。

**3. 要降噪并对相同事件做参数估计：运行 python run_denoised_pe.py。**

把完整2048秒 H1/L1 的 h+n 输入 best.pt，再从模型输出中截取与原始 short_event 完全相同的时间范围。完整输出保存到 denoised_comparison/full_frame，短片段保存到 denoised_comparison/short_event。默认 RUN_PE=True，接着运行降噪短片段的 Bilby 参数估计。

只想降噪时，先改 RUN_PE=False。已有降噪数据，要开始或继续参数估计时，运行 python run_denoised_bilby_only.py。

**4. 要重画论文样式的 corner 图：运行 python plot_paper_corner.py。**

读取原始和降噪后验，分别输出带68%和95%二维轮廓的图，不重新采样。这里是两组后验；不会自动对手动1/10噪声再跑第三组参数估计。

**5. 要比较三种 SNR：运行 python compare_event_snrs.py。**

使用同一事件的原始纯信号作模板，对比 h+n、h+0.1n、模型对 h+n 的输出。在共同频带（当前20–512Hz）内，用各自事件外数据估计的 PSD 做匹配滤波，在事件附近 ±0.1秒寻找 H1/L1 网络峰值。结果保存到 snr_comparison/snr_comparison.csv 和 JSON。

这里的匹配滤波 SNR 与挑选事件时的 GWFAST SNR 定义不同。已有完整降噪数据直接读取；没有则可自动推理，不运行参数估计。

**6. 要看残差高斯图和噪声幅度：运行 python plot_residual_gaussian.py。**

需已有完整模型输出。比较原始残差 n、手动残差0.1n、模型输出减去 h 的残差，输出标准化高斯直方图、共同幅度图和统计表，保存到 residual_gaussian。模型残差同时包含剩余噪声和信号恢复误差。

**7. 要检查事件相对纯噪声背景是否更突出：运行 python compare_noise_background.py。**

从 h+n 减去 h 得到纯噪声 n，分别对 n 和 h+n 做整段模型推理。比较三种情况的背景窗口分数，并标出事件分数。结果保存到 noise_background，主要看 background_histograms.png、background_survival.png 和 background_summary.csv。

该脚本重新估计 PSD，因此事件分数与第5步可能略有差别。它只依赖第1步数据和模型，不依赖参数估计、corner 图或残差图。单事件背景结果不能直接换算成年误报率或总体检出率。

**从头完成上述分析，依次运行：**

    python run_pipeline.py
    python run_bilby_pe.py
    python run_denoised_pe.py
    python plot_paper_corner.py
    python compare_event_snrs.py
    python plot_event_waveforms.py
    python plot_residual_gaussian.py
    python compare_noise_background.py

已有结果的步骤可跳过。只看 SNR、残差和背景时，可以跳过参数估计和 corner 绘图。原始和模型降噪的现有 PE 频带可能不同，且模型会改变噪声统计；现有后验图用于探索性比较，不能仅凭后验变窄认定估计更准确。

## 要画选中事件、加噪和模型降噪波形

在 single_event_v100 文件夹运行：

    python plot_event_waveforms.py

需先完成 run_pipeline.py，并已有 denoised_comparison 中的完整模型输出。没有降噪数据时，可先运行 python compare_event_snrs.py 自动生成；不需要运行参数估计。绘图只读取已有数据，不调用模型。

每张图两列分别为 H1、L1，三行分别为纯信号 h、原始 h+n、模型输出 D(h+n)。每个子图独立设置横轴和纵轴：在当前视图范围内，按各自中央99.8%能量的时间区间加两侧0.1秒余量显示，最短0.5秒；纯信号自动放大到主要波形附近，持续噪声通常保留整个视图。参数可在脚本顶部修改。此范围仅用于画图，不修改保存的数据或参数估计片段。全部保留实际 strain 数值与相对合并时间，不归一化、不拟合增益或移动波形时间；比较时须看各图横纵轴刻度和科学计数法指数，不能只比较曲线高度或宽度。

结果保存在事件目录的 waveform_plots/：

- waveforms_full_frame.png：完整2048秒概览，用最小值/最大值包络显示，避免稀疏抽点漏掉短事件。
- waveforms_short_event.png：与原 short_event 相同范围的波形，保留各文件本身的频段。
- waveforms_short_event_common_band.png：统一到模型频段后的短片段对比，当前通常为20–512Hz。
- waveforms_zoom_common_band.png：共同频带的局部放大图，默认合并前1秒至合并后0.3秒，限制在短片段范围内。
- plot_metadata.json：输入路径、频段及截取位置。

比较前后幅度时优先看 common_band 图片；存储的原始数据和模型输出频段可能不同。参数在脚本顶部修改；换事件时同步 EVENT_DIR 和 DENOISED_ROOT。重复运行会更新同名图片。

## 要测试10组超参数、每组10个事件的 SNR

在 single_event_v100 文件夹运行：

    python batch_snr_10x10/run_batch_snrs.py

不需要提前运行 run_pipeline.py，也不运行参数估计。脚本独立完成 LHS 采样10组种群超参数、各组候选事件采样、GWFAST 筛选、噪声生成、完整2048秒模型推理及三种匹配滤波 SNR 计算。每组选择 GWFAST SNR ≤12 中排名靠前的10个可用事件；每个事件单独注入，并使用独立随机种子的 H1/L1 噪声。同组事件来自相同种群分布，质量、距离等具体事件参数各不相同。

所有配置在 batch_snr_10x10/run_batch_snrs.py 顶部修改，默认结果目录：

    batch_snr_10x10/runs/v100_10x10/
      snr_results.csv                 全部事件三种 SNR 和提升比例
      summary.json                    完成数量及整体统计
      hyperparameters.npz             10组种群超参数
      run_config.json                 本次配置和模型、ASD标识
      noise_asd.txt                   本次 ASD 副本
      pop00000/ ... pop00009/          各组候选参数及每个事件的 result.json

**要看结果：** 打开 snr_results.csv，重点看 snr_original（原始）、snr_manual（信号不变、噪声×0.1）、snr_model（模型降噪）。model_over_original 大于1表示该事件模型 SNR 高于原始。summary.json 的 complete=true 表示100个事件均完成。每完成一个事件立即更新汇总，不必等整批结束。

**要继续中断任务：** 配置不变时重新运行同一命令，默认 RESUME=True，跳过已完成事件。更换配置、模型或 ASD 时使用新的 RUN_ROOT。默认 SAVE_FULL_ARRAYS=False，不保存100套完整波形；需要保存时须提前改为 True。

**要准备文件：** 保留原单事件目录中的 compare_event_snrs.py、compare_noise_background.py、generate_single_event.py、denoiser_model.py，以及 scripts 中的超参数和 CBC 采样脚本、utils.py、gwfast/、O4_mock.txt 和 best.pt（也支持项目根目录的 best.pt）。使用之前能完成生成及模型推理的服务器环境。上传或完整依赖说明见 batch_snr_10x10/README.md。

批量结果使用共同频带、相同模板和搜索窗，各自估计事件外 PSD；筛选 GWFAST SNR 与最终匹配滤波 SNR 定义不同。这是100个筛选事件的 SNR 比较，没有执行纯噪声背景校准，不能直接当作相同误报水平下的检出率。
