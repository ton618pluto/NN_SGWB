from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / 'scripts/single_event_v100'
plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False,
                     'savefig.facecolor': 'white'})
C = {'blue': ('#EAF2FC', '#5082BE'), 'green': ('#EAF6EF', '#57936E'),
     'orange': ('#FFF4E5', '#C5924D'), 'gray': ('#F1F3F6', '#A5AEBB'),
     'purple': ('#F0ECF9', '#9274B8')}

def canvas(title, subtitle, height=8.5):
    fig, ax = plt.subplots(figsize=(18, height))
    fig.subplots_adjust(left=.025, right=.975, bottom=.055, top=.86)
    ax.set(xlim=(0, 18), ylim=(0, 8))
    ax.axis('off')
    fig.text(.04, .945, title, fontsize=24, weight='bold', color='#20354B', va='top')
    fig.text(.04, .882, subtitle, fontsize=12, color='#5C6B7A', va='top')
    return fig, ax

def box(ax, x, y, w, h, title, body='', color='blue', size=14):
    fill, stroke = C[color]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.025,rounding_size=0.12',
                              facecolor=fill, edgecolor=stroke, linewidth=1.5))
    ax.text(x+w/2, y+h*.66 if body else y+h/2, title, ha='center', va='center',
            fontsize=size, weight='bold', color='#243B53')
    if body:
        ax.text(x+w/2, y+h*.29, body, ha='center', va='center', fontsize=11,
                color='#536476', linespacing=1.6)

def arrow(ax, a, b, label='', offset=(0, .20), color='#687C91'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=16,
                                linewidth=1.6, color=color, shrinkA=4, shrinkB=4))
    if label:
        ax.text((a[0]+b[0])/2+offset[0], (a[1]+b[1])/2+offset[1], label,
                ha='center', va='center', fontsize=10, color=color,
                bbox=dict(facecolor='white', edgecolor='none', pad=2))

def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(path)

# 01: Data construction, including noise branch and short segment.
fig, ax = canvas('单事件数据生成流程', '从种群参数采样到单事件时间序列与短片段')
xs = [0.25, 4.75, 9.25, 13.75]
items = [('种群超参数采样', 'LHS 采样\n定义质量、红移等分布'),
         ('候选事件参数采样', '质量、距离、方向\n合并时间等'),
         ('选定一个目标事件', '筛选符合条件的事件\n其余候选事件不注入'),
         ('生成探测器波形', '由选中事件参数生成\nH1 / L1 信号 h')]
for x, (title, body) in zip(xs, items):
    box(ax, x, 5.6, 3.8, 1.65, title, body)
for a, b in zip(xs, xs[1:]):
    arrow(ax, (a+3.8, 6.42), (b, 6.42))
box(ax, .25, 2.2, 3.8, 1.65, '生成高斯噪声', 'O4_mock.txt 给定噪声强度\nH1 / L1 噪声 n', 'orange')
box(ax, 4.75, 2.2, 3.8, 1.65, '单事件与噪声叠加', 'd = h + n\n每段只有一个注入事件', 'green')
box(ax, 9.25, 2.2, 3.8, 1.65, '保存完整时间序列', '时长 2048 s；采样率 2048 Hz\n纯信号与信号加噪声 GWF', 'green')
box(ax, 13.75, 2.2, 3.8, 1.65, '截取事件短片段', '物理波形时长 + 边缘余量\n保存至 short_event', 'purple')
arrow(ax, (4.05, 3.02), (4.75, 3.02))
arrow(ax, (8.55, 3.02), (9.25, 3.02))
arrow(ax, (13.05, 3.02), (13.75, 3.02))
ax.plot([15.65, 15.65, 6.65], [5.6, 4.7, 4.7], color='#687C91', lw=1.6)
arrow(ax, (6.65, 4.7), (6.65, 3.85))
ax.text(11, 4.91, '只注入目标事件的波形', ha='center', fontsize=11, color='#536476')
ax.text(.25, .8, '同时保存：注入事件真实参数、分析配置与噪声 ASD，便于复现。',
        fontsize=12, color='#536476')
save(fig, 'data_flow_01_generation.png')

# 02: Explicit isolation logic, no other candidates enter the data.
fig, ax = canvas('为什么数据里只有一个事件？', '采样多个候选事件，但只生成并注入选中的目标事件')
box(ax, .4, 4.4, 3.6, 1.8, '候选事件参数集合', '事件 1、事件 2、…、事件 N\n此时只是参数记录')
box(ax, 5.1, 5.3, 3.8, 1.65, '选中的目标事件', '保留它的物理参数', 'blue')
box(ax, 5.1, 2.6, 3.8, 1.65, '其他候选事件', '不生成并注入这些事件\n不会进入混合时间序列', 'gray')
arrow(ax, (4, 5.5), (5.1, 6.1))
arrow(ax, (4, 4.9), (5.1, 3.4), color='#9AA5B1')
box(ax, 10, 5.3, 3.6, 1.65, '生成目标事件波形', 'H1 / L1 的信号 h')
arrow(ax, (8.9, 6.12), (10, 6.12))
box(ax, 10, 2.1, 3.6, 1.65, '生成原始强度噪声', 'O4_mock.txt → 噪声 n', 'orange')
box(ax, 14.6, 4.1, 3, 1.9, '单事件 + 噪声', 'd = h + n\n完整时长 2048 s', 'green')
arrow(ax, (13.6, 6.1), (14.6, 5.55), 'h', (0, .25))
arrow(ax, (13.6, 2.95), (14.6, 4.45), 'n', (0, -.15))
ax.text(.4, .7, '时间裁剪只能选取时间范围；单事件的前提来自“只注入一个事件”，而不是裁剪能够分离重叠信号。',
        fontsize=12, color='#536476')
save(fig, 'data_flow_02_single_injection.png')

# 03: All three data products, same full frame, same crop boundaries.
fig, ax = canvas('原始数据与降噪数据的构造流程', '三种数据共享同一事件；模型输入为完整 2048 秒 H1 / L1 时间序列')
box(ax, .3, 3.5, 3.4, 1.7, '单事件信号与噪声', '选中事件波形 h\n原始强度高斯噪声 n')
branches = [(6.05, '原始数据', 'd = h + n', 'blue'),
            (3.45, '手动降低噪声', 'd = h + 0.1 n\n信号 h 保持不变', 'orange'),
            (.85, '模型降噪', '完整 h + n → best.pt\n按模型配置还原输出', 'green')]
for y, title, body, color in branches:
    box(ax, 5.1, y, 4.5, 1.65, title, body, color)
    box(ax, 11.0, y, 3.3, 1.65, '截取相同时间范围', '统一使用原始事件的\n短片段起止时间', color, size=13)
    arrow(ax, (9.6, y+.825), (11, y+.825))
    ax.plot([4.3, 4.3], [min(4.35, y+.825), max(4.35, y+.825)], color='#687C91', lw=1.6)
    arrow(ax, (4.3, y+.825), (5.1, y+.825))
arrow(ax, (3.7, 4.35), (4.3, 4.35))
box(ax, 15.5, 3.4, 2.2, 1.9, '对齐的事件片段', '同一事件\n同一采样率\n同一时间范围', 'purple', size=13)
for y, _, _, _ in branches:
    ax.plot([14.3, 14.9], [y+.825, y+.825], color='#687C91', lw=1.6)
ax.plot([14.9, 14.9], [1.675, 6.875], color='#687C91', lw=1.6)
arrow(ax, (14.9, 4.35), (15.5, 4.35))
save(fig, 'data_flow_03_comparison.png')
