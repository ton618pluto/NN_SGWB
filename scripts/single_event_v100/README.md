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
| 比较事件相对纯噪声背景是否更突出 | python compare_noise_background.py | 已有 run_pipeline.py 的完整数据和 short_event 即可；对纯噪声及信号加噪声各做一次整段模型推理，不运行 PE |
| 重新提取事件短片段 | python extract_event_segment.py | 从完整序列提取，已有 short_event 自动备份；之后需相应更新降噪片段和参数估计 |

**从头执行的常用顺序：**

    python run_pipeline.py
    python run_bilby_pe.py
    python run_denoised_pe.py
    python plot_paper_corner.py
    python compare_event_snrs.py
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
      noise_background/                  纯噪声背景图、事件分数及超过事件的窗口计数

**文件准备：** 从头生成还需要上一级 scripts 中的 draw_hyperparameters_LHS_v7.py、当前修改版 draw_CBC_params_diff_seconds_no_snr_cut.py、utils.py、gwfast/ 和 O4_mock.txt。降噪需要 scripts/best.pt，以及本文件夹的 denoiser_model.py 和 run_denoised_pe.py。保留服务器已配置好的科学计算环境。

**读结果时注意：** 筛选 SNR 用 GWFAST，默认 10–1024 Hz；三种匹配滤波 SNR 使用模型与数据的公共频带，当前为 20–512 Hz。采样率均保持 2048 Hz。噪声振幅乘 0.1 时信号不变。降噪后的滤波统计量尚未做检测显著性校准。高斯图各自标准化后会隐藏幅度差异，要结合 std / original 是否接近 0.1 判断噪声抑制程度。

**要做纯噪声背景诊断：** 直接运行 python compare_noise_background.py。不需要先跑 PE、残差图或 compare_event_snrs.py。需保留本目录的 compare_event_snrs.py、denoiser_model.py，以及上一级的 best.pt。参数在新脚本顶部修改。

输出 background_histograms.png/pdf、background_survival.png/pdf，以及 background_summary.csv/json、background_peaks.csv 和 background_statistics.npz。摘要中 background_ge_event / background_windows 是“背景窗口中有多少分数达到或超过事件”；同时给出相同背景比例下的阈值及事件是否超过阈值。背景图红线是事件，黑虚线是默认 95% 背景分位数。

新脚本用前段纯噪声估计每种情况的 PSD，用后段时间窗口评估背景，事件也用相同 PSD 重新算，因此事件 SNR 可能与旧脚本略有差别。原始噪声和 1/10 噪声经各自 PSD 归一化后，背景分数应基本相同，理想降噪的优势应体现在事件分数上。重复运行会更新 noise_background 下同名诊断结果。

这是单事件、单段噪声、固定模板的诊断；窗口及模型输出仍可能相关。不能据此给出年误报率或总体检出率，零个背景超过事件也不代表误报概率为零。
