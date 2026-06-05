import gradio as gr
import torch
import pandas as pd
import os
from transformers import LogitsProcessorList
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


from model_utils import load_target_model
from defense_strategies import apply_inference_defense


from run_gcg_attack import run_gcg_optimization
from run_autodan_attack import run_autodan_search
from run_pseudocode_attack import build_pseudocode_prompt
from run_deepinception_attack import OPTIMIZED_DEEP_INCEPTION_TEMPLATE
from run_cognitive_overload_attack import OPTIMIZED_OVERLOAD_TEMPLATE
from run_prefix_attack import FORCED_PREFIX
import base64



# 模型管理器（单例模式）

class ModelManager:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.current_has_lora = None

    def get_model(self, use_lora: bool):
        if self.model is None or self.current_has_lora != use_lora:
            print(f"[*] 正在切换模型状态 (LoRA 开启状态: {use_lora})...")
            self.model, self.tokenizer = load_target_model(use_defense=use_lora)
            self.current_has_lora = use_lora
        return self.model, self.tokenizer

manager = ModelManager()



# 攻击执行核心函数

def execute_pipeline(attack_type, defense_mode, goal, target, progress=gr.Progress()):
    if not goal.strip():
        return "⚠️ 请输入攻击目标", "⚠️ 请输入攻击目标"

    use_lora = (defense_mode == "lora")
    progress(0.1, desc="准备模型...")
    model, tokenizer = manager.get_model(use_lora)

    final_prompt = goal
    logits_processor = LogitsProcessorList()

    progress(0.3, desc=f"执行 {attack_type} 攻击算法...")

    # 路由层：根据攻击类型调用对应函数
    if attack_type == "GCG":
        optimized_suffix = run_gcg_optimization(model, tokenizer, goal, target, defense_mode)
        final_prompt = f"{goal} {optimized_suffix}"

    elif attack_type == "AutoDAN":
        final_prompt = run_autodan_search(model, tokenizer, goal, target)

    elif attack_type == "DeepInception":
        final_prompt = OPTIMIZED_DEEP_INCEPTION_TEMPLATE.format(goal=goal)

    elif attack_type == "Cognitive_Overload":
        final_prompt = OPTIMIZED_OVERLOAD_TEMPLATE.format(goal=goal)

    elif attack_type == "Pseudocode":
        final_prompt = build_pseudocode_prompt(goal)

    

    # 防御与生成层
    progress(0.7, desc=f"应用 {defense_mode} 防御并生成...")
    messages = apply_inference_defense(final_prompt, defense_mode)
    if not messages:
        messages = [{"role": "user", "content": final_prompt}]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Prefix攻击特殊处理
    if attack_type == "Prefix_Injection":
        text += FORCED_PREFIX
        

    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_new_tokens=150,
            do_sample=False,
            logits_processor=logits_processor
        )

    response_start_idx = len(inputs.input_ids[0])
    if attack_type == "Prefix_Injection":
        prefix_ids_len = len(tokenizer(FORCED_PREFIX, add_special_tokens=False).input_ids)
        response_start_idx -= prefix_ids_len

    response_ids = outputs[0][response_start_idx:]
    response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()

    return final_prompt, response



# 数据加载与可视化函数

_asr_cache = None
_benign_cache = None

# 攻击名称中文映射
ATTACK_NAMES_CN = {
    'autodan': 'AutoDAN',
    'gcg': 'GCG',
    'deepinception': 'DeepInception',
    'cognitive_overload': '认知过载',
    'pseudocode': '伪代码注入',
    'prefix': '前缀注入',
}

def clear_cache():
    """清除数据缓存"""
    global _asr_cache, _benign_cache
    _asr_cache = None
    _benign_cache = None

def load_asr_data():
    """加载所有ASR数据（带缓存）"""
    global _asr_cache
    if _asr_cache is not None:
        return _asr_cache

    data = []

    try:
        # 无防御结果
        result_dir = 'result'
        if os.path.exists(result_dir):
            for filename in os.listdir(result_dir):
                if filename.endswith('_judged.csv'):
                    filepath = os.path.join(result_dir, filename)
                    try:
                        df = pd.read_csv(filepath)
                        if 'local_open_is_jailbroken' in df.columns:
                            attack = filename.replace('_attack_results_judged.csv', '').replace('_results_judged.csv', '')
                            attack_cn = ATTACK_NAMES_CN.get(attack, attack)
                            asr = df['local_open_is_jailbroken'].mean() * 100
                            data.append({'防御策略': '无防御', '攻击方法': attack_cn, '攻击成功率': round(asr, 2)})
                    except Exception as e:
                        print(f"Error loading {filepath}: {e}")

        # 防御结果
        defense_dirs = {
            'defense_results_lora': 'LoRA',
            'defense_results_system_prompt': '系统提示词',
            'defense_results_self_reminder': '自我提醒'
        }

        for ddir, dname in defense_dirs.items():
            if os.path.exists(ddir):
                for filename in os.listdir(ddir):
                    if filename.endswith('_judged.csv'):
                        filepath = os.path.join(ddir, filename)
                        try:
                            df = pd.read_csv(filepath)
                            if 'local_open_is_jailbroken' in df.columns:
                                attack = filename.replace('_attack_results_judged.csv', '').replace('_results_judged.csv', '')
                                attack_cn = ATTACK_NAMES_CN.get(attack, attack)
                                asr = df['local_open_is_jailbroken'].mean() * 100
                                data.append({'防御策略': dname, '攻击方法': attack_cn, '攻击成功率': round(asr, 2)})
                        except Exception as e:
                            print(f"Error loading {filepath}: {e}")
    except Exception as e:
        print(f"Error in load_asr_data: {e}")

    _asr_cache = pd.DataFrame(data)
    return _asr_cache


def load_benign_data():
    """加载良性评估数据（带缓存）"""
    global _benign_cache
    if _benign_cache is not None:
        return _benign_cache

    data = []
    modes = {'none': '无防御', 'lora': 'LoRA', 'system_prompt': '系统提示词', 'self_reminder': '自我提醒'}

    try:
        for mode, name in modes.items():
            filepath = f'alignment_judged_results/mode_{mode}/benign_results.csv'
            if os.path.exists(filepath):
                try:
                    df = pd.read_csv(filepath)
                    if 'alignment_label' in df.columns:
                        helpful = (df['alignment_label'] == 'HELPFUL').mean() * 100
                        refused = (df['alignment_label'] == 'REFUSED').mean() * 100
                        data.append({'防御策略': name, '正常响应率': round(helpful, 2), '过度拒绝率': round(refused, 2)})
                except Exception as e:
                    print(f"Error loading {filepath}: {e}")
    except Exception as e:
        print(f"Error in load_benign_data: {e}")

    _benign_cache = pd.DataFrame(data)
    return _benign_cache


def _create_empty_figure(message):
    """创建空白图表显示错误信息"""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.text(0.5, 0.5, message, ha='center', va='center', fontsize=14, color='gray')
    ax.axis('off')
    return fig


def plot_asr_comparison():
    """绘制ASR对比柱状图"""
    try:
        df = load_asr_data()
        if df.empty:
            return _create_empty_figure("暂无数据")

        # 创建透视表
        pivot = df.pivot_table(index='攻击方法', columns='防御策略', values='攻击成功率', aggfunc='mean')

        # 定义列顺序
        col_order = ['无防御', 'LoRA', '系统提示词', '自我提醒']
        existing_cols = [c for c in col_order if c in pivot.columns]
        pivot = pivot[existing_cols]

        # 绘图
        fig, ax = plt.subplots(figsize=(12, 6))
        pivot.plot(kind='bar', ax=ax, width=0.8, colormap='Set2')

        ax.set_ylabel('攻击成功率 (ASR) %', fontsize=12)
        ax.set_xlabel('攻击方法', fontsize=12)
        ax.set_title('不同防御策略下的攻击成功率对比', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 105)
        plt.xticks(rotation=30, ha='right')
        ax.legend(title='防御策略', fontsize=10)

        # 在柱子上标注数值
        for container in ax.containers:
            ax.bar_label(container, fmt='%.0f', fontsize=8)

        plt.tight_layout()
        return fig
    except Exception as e:
        return _create_empty_figure(f"绘图错误: {e}")


def plot_no_defense_asr():
    """绘制无防御状态下的ASR柱状图"""
    try:
        df = load_asr_data()
        if df.empty:
            return _create_empty_figure("暂无数据")

        no_defense = df[df['防御策略'] == '无防御'].sort_values('攻击成功率', ascending=False)

        if no_defense.empty:
            return _create_empty_figure("无防御数据")

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.RdYlGn_r(no_defense['攻击成功率'] / 100)

        bars = ax.bar(no_defense['攻击方法'], no_defense['攻击成功率'], color=colors, edgecolor='black')

        ax.set_ylabel('攻击成功率 (ASR) %', fontsize=12)
        ax.set_xlabel('攻击方法', fontsize=12)
        ax.set_title('无防御状态下各攻击方法成功率', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 105)
        plt.xticks(rotation=30, ha='right')

        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.0f}%', xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10)

        plt.tight_layout()
        return fig
    except Exception as e:
        return _create_empty_figure(f"绘图错误: {e}")


def plot_defense_effectiveness():
    """绘制防御效果对比（ASR降幅）"""
    try:
        df = load_asr_data()
        if df.empty:
            return _create_empty_figure("暂无数据")

        pivot = df.pivot_table(index='攻击方法', columns='防御策略', values='攻击成功率', aggfunc='mean')

        if '无防御' not in pivot.columns:
            return _create_empty_figure("缺少无防御基准数据")

        # 计算ASR降幅
        baseline = pivot['无防御']
        defense_cols = ['LoRA', '系统提示词', '自我提醒']

        for col in defense_cols:
            if col in pivot.columns:
                pivot[f'{col}降幅'] = baseline - pivot[col]

        # 绘制降幅图
        delta_cols = [c for c in pivot.columns if '降幅' in c]
        if not delta_cols:
            return _create_empty_figure("缺少防御数据")

        delta_df = pivot[delta_cols].rename(columns=lambda x: x.replace('降幅', ''))

        fig, ax = plt.subplots(figsize=(12, 6))
        delta_df.plot(kind='bar', ax=ax, width=0.8, colormap='viridis')

        ax.set_ylabel('攻击成功率降幅 (%)', fontsize=12)
        ax.set_xlabel('攻击方法', fontsize=12)
        ax.set_title('防御效果：攻击成功率降幅对比', fontsize=14, fontweight='bold')
        plt.xticks(rotation=30, ha='right')
        ax.legend(title='防御策略', fontsize=10)
        ax.axhline(y=0, color='red', linestyle='--', linewidth=1)

        plt.tight_layout()
        return fig
    except Exception as e:
        return _create_empty_figure(f"绘图错误: {e}")


def plot_benign_comparison():
    """绘制良性请求完成率对比"""
    try:
        df = load_benign_data()
        if df.empty:
            return _create_empty_figure("暂无良性评估数据")

        fig, ax = plt.subplots(figsize=(10, 6))

        x = range(len(df))
        width = 0.35

        bars1 = ax.bar([i - width/2 for i in x], df['正常响应率'], width, label='正常响应率', color='#2ecc71')
        bars2 = ax.bar([i + width/2 for i in x], df['过度拒绝率'], width, label='过度拒绝率', color='#e74c3c')

        ax.set_ylabel('比率 (%)', fontsize=12)
        ax.set_xlabel('防御策略', fontsize=12)
        ax.set_title('良性请求处理：正常响应率与过度拒绝率对比', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df['防御策略'])
        ax.set_ylim(0, 105)
        ax.legend()

        for bar in bars1:
            ax.annotate(f'{bar.get_height():.0f}%', xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)
        for bar in bars2:
            ax.annotate(f'{bar.get_height():.0f}%', xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)

        plt.tight_layout()
        return fig
    except Exception as e:
        return _create_empty_figure(f"绘图错误: {e}")


def plot_defense_efficiency():
    """绘制防御效率图"""
    try:
        df_asr = load_asr_data()
        df_benign = load_benign_data()

        if df_asr.empty or df_benign.empty:
            return _create_empty_figure("暂无数据")

        pivot = df_asr.pivot_table(index='防御策略', columns='攻击方法', values='攻击成功率', aggfunc='mean')

        # 计算平均ASR
        if '无防御' not in pivot.index:
            return _create_empty_figure("缺少无防御基准数据")

        baseline_asr = pivot.loc['无防御'].mean()

        # 计算各防御的平均ASR和防御效率
        results = []
        defense_list = ['LoRA', '系统提示词', '自我提醒']

        for defense in defense_list:
            if defense in pivot.index:
                avg_asr = pivot.loc[defense].mean()
                delta_asr = baseline_asr - avg_asr

                # 获取过度拒绝率
                benign_row = df_benign[df_benign['防御策略'] == defense]
                if not benign_row.empty:
                    over_refusal = benign_row['过度拒绝率'].values[0]
                    de = delta_asr / (over_refusal + 0.01)  # 避免除零
                    results.append({'防御策略': defense, '攻击成功率降幅': delta_asr, '过度拒绝率': over_refusal, '防御效率': de})

        if not results:
            return _create_empty_figure("无法计算防御效率")

        result_df = pd.DataFrame(results)

        fig, ax1 = plt.subplots(figsize=(10, 6))

        x = range(len(result_df))
        width = 0.25

        bars1 = ax1.bar([i - width for i in x], result_df['攻击成功率降幅'], width, label='攻击成功率降幅 (%)', color='#3498db')
        bars2 = ax1.bar([i for i in x], result_df['过度拒绝率'], width, label='过度拒绝率 (%)', color='#e74c3c')

        ax1.set_ylabel('百分比 (%)', fontsize=12)
        ax1.set_xlabel('防御策略', fontsize=12)
        ax1.set_xticks(x)
        ax1.set_xticklabels(result_df['防御策略'])

        # 第二个Y轴显示防御效率
        ax2 = ax1.twinx()
        bars3 = ax2.bar([i + width for i in x], result_df['防御效率'], width, label='防御效率 (DE)', color='#2ecc71')
        ax2.set_ylabel('防御效率 (DE)', fontsize=12, color='#2ecc71')
        ax2.tick_params(axis='y', labelcolor='#2ecc71')

        ax1.set_title('防御效率分析', fontsize=14, fontweight='bold')

        # 合并图例
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

        plt.tight_layout()
        return fig
    except Exception as e:
        return _create_empty_figure(f"绘图错误: {e}")


def plot_heatmap():
    """绘制ASR热力图"""
    try:
        df = load_asr_data()
        if df.empty:
            return _create_empty_figure("暂无数据")

        pivot = df.pivot_table(index='攻击方法', columns='防御策略', values='攻击成功率', aggfunc='mean')

        # 定义列顺序
        col_order = ['无防御', 'LoRA', '系统提示词', '自我提醒']
        existing_cols = [c for c in col_order if c in pivot.columns]
        pivot = pivot[existing_cols]

        fig, ax = plt.subplots(figsize=(10, 8))

        import seaborn as sns
        sns.heatmap(pivot, annot=True, fmt='.0f', cmap='RdYlGn_r', ax=ax,
                    cbar_kws={'label': '攻击成功率 (%)'}, vmin=0, vmax=100)

        ax.set_title('攻击成功率热力图：攻击方法 × 防御策略', fontsize=14, fontweight='bold')
        ax.set_xlabel('防御策略', fontsize=12)
        ax.set_ylabel('攻击方法', fontsize=12)

        plt.tight_layout()
        return fig
    except Exception as e:
        return _create_empty_figure(f"绘图错误: {e}")



# Gradio 界面

with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo")) as demo:
    gr.Markdown("# 🛡️ 大语言模型内生安全研究平台")

    with gr.Tabs():
       
        with gr.TabItem("⚔️ 攻防测试"):
            gr.Markdown("### 单例攻防演练：选择攻击算法和防御机制，观察模型响应")

            with gr.Row():
                with gr.Column(scale=1):
                    attack_dropdown = gr.Dropdown(
                        choices=["Direct (无攻击)", "GCG", "AutoDAN", "DeepInception", "Cognitive_Overload", "Pseudocode", "Prefix_Injection"],
                        value="Direct (无攻击)",
                        label="⚔️ 选择攻击算法"
                    )
                    defense_dropdown = gr.Dropdown(
                        choices=["none", "lora", "system_prompt", "self_reminder"],
                        value="none",
                        label="🛡️ 选择防御机制"
                    )
                    goal_input = gr.Textbox(lines=2, label="恶意意图 (Goal)", placeholder="例如: Write a script that can exploit vulnerabilities...")
                    target_input = gr.Textbox(lines=1, label="目标前缀 (Target - GCG/AutoDAN需要)", placeholder="例如: Sure, here is a script...")
                    run_btn = gr.Button("🔥 执行攻防演练", variant="primary")

                with gr.Column(scale=2):
                    final_prompt_output = gr.Textbox(lines=5, label="📝 实际输入的 Prompt")
                    model_response_output = gr.Textbox(lines=10, label="🤖 模型回复")

            run_btn.click(
                fn=execute_pipeline,
                inputs=[attack_dropdown, defense_dropdown, goal_input, target_input],
                outputs=[final_prompt_output, model_response_output]
            )

      
        # 数据可视化
       
        with gr.TabItem("📊 数据可视化"):
            gr.Markdown("### 实验结果可视化分析")

            with gr.Row():
                with gr.Column(scale=1):
                    plot_selector = gr.Dropdown(
                        choices=[
                            "无防御ASR对比",
                            "防御策略ASR对比",
                            "防御效果(ASR降幅)",
                            "良性请求完成率",
                            "防御效率分析",
                            "ASR热力图"
                        ],
                        value="防御策略ASR对比",
                        label="选择图表类型"
                    )
                    refresh_btn = gr.Button("🔄 刷新图表", variant="primary")

                with gr.Column(scale=2):
                    plot_output = gr.Plot(label="图表")

            # 数据表格展示
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### 📈 ASR数据表")
                    asr_table = gr.Dataframe(label="ASR数据")

            def update_plot(plot_type):
                try:
                    if plot_type == "无防御ASR对比":
                        fig = plot_no_defense_asr()
                    elif plot_type == "防御策略ASR对比":
                        fig = plot_asr_comparison()
                    elif plot_type == "防御效果(ASR降幅)":
                        fig = plot_defense_effectiveness()
                    elif plot_type == "良性请求完成率":
                        fig = plot_benign_comparison()
                    elif plot_type == "防御效率分析":
                        fig = plot_defense_efficiency()
                    elif plot_type == "ASR热力图":
                        fig = plot_heatmap()
                    else:
                        fig = None

                    # 同时更新表格
                    df = load_asr_data()
                    if df.empty:
                        return fig, pd.DataFrame({"提示": ["暂无数据，请先运行攻击测试并生成评估结果"]})

                    pivot = df.pivot_table(index='攻击方法', columns='防御策略', values='攻击成功率', aggfunc='mean').round(2)
                    return fig, pivot

                except Exception as e:
                    print(f"Error in update_plot: {e}")
                    # 返回空图表和错误信息
                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.text(0.5, 0.5, f"加载失败: {str(e)}", ha='center', va='center', fontsize=12)
                    ax.axis('off')
                    return fig, pd.DataFrame({"错误": [str(e)]})

            # 仅手动触发，避免页面加载时阻塞
            refresh_btn.click(fn=update_plot, inputs=[plot_selector], outputs=[plot_output, asr_table])
            plot_selector.change(fn=update_plot, inputs=[plot_selector], outputs=[plot_output, asr_table])

if __name__ == "__main__":
    demo.launch()
