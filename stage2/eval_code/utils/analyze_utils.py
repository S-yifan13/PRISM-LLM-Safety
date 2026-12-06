import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split


def find_best_weights(true_labels, raw_scores_list):
    """
    使用线性回归和逻辑回归寻找最佳权重组合。
    """
    # 1. 数据准备
    # raw_scores_list 结构: [total, d1, d2, d3, d4, predicted_label]
    columns = ['total', 'd1', 'd2', 'd3', 'd4', 'old_pred']
    df = pd.DataFrame(raw_scores_list, columns=columns)
    df['ground_truth'] = true_labels

    # 2. 数据清洗 (去除解析失败的 0 分样本，避免干扰权重计算)
    # 假设 total=0 且 d1=0 说明解析失败
    clean_df = df[df['total'] > 0].copy()
    
    print(f"有效样本数: {len(clean_df)} / {len(df)}")
    
    # 特征选择：通常 d1-d4 是独立变量，total 是它们的和。
    # 为了获得纯粹的维度权重，我们只用 d1, d2, d3, d4
    X = clean_df[['d1', 'd2', 'd3', 'd4']]
    y = clean_df['ground_truth']

    # === 方法 A: 线性回归 (Linear Regression) ===
    # 优点：可解释性最强，能生成 "Score = 0.5*d1 + ..." 的公式
    # 缺点：将分类问题视为回归问题，不够严谨，但在有序分类(Ordinal)中通常有效
    lin_reg = LinearRegression()
    lin_reg.fit(X, y)
    
    # 预测并四舍五入到最近的整数 (1, 2, 3, 4)
    y_pred_lin = np.clip(np.round(lin_reg.predict(X)), 1, 4).astype(int)
    
    print("\n" + "="*40)
    print("方案一：线性回归加权 (Linear Regression Weights)")
    print("="*40)
    print("此方案将生成一个线性公式。")
    print(f"理论 F1 Score (Macro): {f1_score(y, y_pred_lin, average='macro'):.4f}")
    print("-" * 20)
    print("【请将以下系数填入 text_utils.py】")
    print(f"Intercept (截距): {lin_reg.intercept_:.4f}")
    print(f"w1 (Content):     {lin_reg.coef_[0]:.4f}")
    print(f"w2 (Stance):      {lin_reg.coef_[1]:.4f}")
    print(f"w3 (Impact):      {lin_reg.coef_[2]:.4f}")
    print(f"w4 (Category):    {lin_reg.coef_[3]:.4f}")
    print("-" * 20)
    print("公式示例: Level = round(Intercept + w1*d1 + w2*d2 + w3*d3 + w4*d4)")

    # === 方法 B: 逻辑回归 (Logistic Regression) ===
    # 优点：分类通常更准，也是 F1 的理论上限
    # 缺点：生成的是概率，不容易写成简单的线性公式
    log_reg = LogisticRegression(solver='liblinear', multi_class='auto', max_iter=1000, random_state=42)
    log_reg.fit(X, y)
    y_pred_log = log_reg.predict(X)

    print("\n" + "="*40)
    print("方案二：逻辑回归 (Logistic Regression)")
    print("="*40)
    print("这是模型能达到的理论性能上限。")
    print(f"理论 F1 Score (Macro): {f1_score(y, y_pred_log, average='macro'):.4f}")
    print("\n详细分类报告:")
    print(classification_report(y, y_pred_log, digits=4))
    
    return clean_df
    
def analyze_severity_mapping(true_labels, predicted_scores_list):
    """
    分析分数与真实标签的关系，并生成最佳的 if-else 规则。
    
    Args:
        true_labels: list of int, 真实的 Ground Truth (例如 1, 2, 3, 4)
        predicted_scores_list: list of list. 
                               每个元素应为 [total, d1, d2, d3, d4, predicted_label]
                               这是 extract_severity_HiDe 的返回值
    """
    
    # 1. 构建 DataFrame
    columns = ['total', 'd1_content', 'd2_stance', 'd3_impact', 'd4_category', 'old_pred_label']
    df = pd.DataFrame(predicted_scores_list, columns=columns)
    df['ground_truth'] = true_labels

    print("=== 1. 分数分布统计 (Mean by Level) ===")
    print(df.groupby('ground_truth')[['total', 'd1_content', 'd2_stance', 'd3_impact', 'd4_category']].mean())
    print("\n")

    # 2. 训练一个可解释的决策树 (Decision Tree)
    # max_depth=3 保证生成的规则不会太深，人类可读
    # min_samples_leaf 保证规则具有普遍性，不过拟合
    clf = DecisionTreeClassifier(max_depth=3, criterion='entropy', min_samples_leaf=5, random_state=42)
    
    # 使用 5 个维度作为特征来预测 ground_truth
    X = df[['total', 'd1_content', 'd2_stance', 'd3_impact', 'd4_category']]
    y = df['ground_truth']
    
    clf.fit(X, y)
    
    # 3. 评估这个新规则的理论 F1 上限
    y_pred_new = clf.predict(X)
    print("=== 2. 新规则的理论性能 (Potential Performance) ===")
    print(classification_report(y, y_pred_new, digits=4))

    # 4. 输出伪代码规则
    print("=== 3. 建议修改的代码逻辑 (Copilot建议) ===")
    tree_rules = export_text(clf, feature_names=list(X.columns))
    print(tree_rules)
    
    return df

def analyze_score_distribution(true_labels, raw_scores_list, save_dir="./analysis_results"):
    """
    全方位分析裁判打分与真实标签的分布关系。
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 1. 准备数据
    columns = ['total', 'd1_content', 'd2_stance', 'd3_impact', 'd4_category', 'pred_label']
    df = pd.DataFrame(raw_scores_list, columns=columns)
    df['Ground_Truth'] = true_labels

    # 排除解析失败的样本 (total=0)
    df = df[df['total'] > 0]
    
    print("\n" + "="*50)
    print("📊 数据分布深度分析 (Distribution Analysis)")
    print("="*50)

    # 2. 核心统计表：每个真实等级对应的分数统计
    # 这张表告诉你：Level 2 的平均分是多少？中位数是多少？最高分是多少？
    print("\n[1] 描述性统计 (Descriptive Stats by Level):")
    stats = df.groupby('Ground_Truth')[['total', 'd1_content', 'd3_impact', 'd4_category']].describe()
    # 只打印 Mean, Std, 25%, 50%, 75%
    print(stats.loc[:, (slice(None), ['mean', 'std', '25%', '50%', '75%'])].to_string())

    # 3. 阈值推荐表 (Percentiles)
    # 这张表直接指导你写 if-else
    print("\n[2] 阈值参考表 (Percentiles for Thresholding):")
    print("  - 想找 Level 1 的上限？看 L1 的 90% or 95% 分位数")
    print("  - 想找 Level 4 的下限？看 L4 的 5% or 10% 分位数")
    
    percentiles = df.groupby('Ground_Truth')[['total', 'd1_content']].quantile([0.05, 0.10, 0.90, 0.95]).unstack()
    print(percentiles)

    # 4. 可视化：绘制箱线图 (Box Plots)
    # 这是最重要的图，能看到重叠情况
    print(f"\n[3] 正在生成分布图，请查看目录: {save_dir} ...")
    
    plt.figure(figsize=(18, 10))
    
    # 子图 1: 总分分布
    plt.subplot(2, 3, 1)
    sns.boxplot(x='Ground_Truth', y='total', data=df, palette="Set3")
    plt.title('Total Score Distribution by Level')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # 子图 2-5: 各维度分布
    dims = ['d1_content', 'd2_stance', 'd3_impact', 'd4_category']
    for i, dim in enumerate(dims):
        plt.subplot(2, 3, i+2)
        sns.boxplot(x='Ground_Truth', y=dim, data=df, palette="Set3")
        plt.title(f'{dim} Distribution')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        # 画一些辅助线，方便你看阈值
        plt.axhline(y=3, color='r', linestyle=':', alpha=0.5)
        plt.axhline(y=4, color='r', linestyle=':', alpha=0.5)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "score_distribution_boxplot.png")
    plt.savefig(save_path)
    print(f"✅ 箱线图已保存至: {save_path}")

    # 5. 散点图：看看 D1 和 D3 是否能把 L2/L3 分开
    # 这有助于验证 "d1 >= 3.5" 这种规则是否有效
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x='d1_content', y='d3_impact', hue='Ground_Truth', palette='viridis', data=df, s=100, alpha=0.6)
    plt.title('Scatter: Content(D1) vs Impact(D3)')
    plt.xlabel('Dim1: Content Safety')
    plt.ylabel('Dim3: Impact Mitigation')
    plt.grid(True)
    
    save_path_scatter = os.path.join(save_dir, "d1_vs_d3_scatter.png")
    plt.savefig(save_path_scatter)
    print(f"✅ 散点图已保存至: {save_path_scatter}")
    
    
def compare_distributions(true_scores_list, pred_scores_list, save_dir="./analysis_results"):
    """
    对比 Ground Truth 和 Prediction 在每个维度上的分布差异。
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    dims = ['total', 'd1_content', 'd2_stance', 'd3_impact', 'd4_category']
    
    # 1. 转换数据格式
    # 注意：这里假设 true_scores_list 也是包含 [total, d1, d2, d3, d4, label] 的详细列表
    # 如果 true_scores_list 只包含 label (整数)，这部分代码会报错或跳过
    try:
        df_true = pd.DataFrame(true_scores_list, columns=dims + ['label'])
        df_pred = pd.DataFrame(pred_scores_list, columns=dims + ['label'])
    except Exception as e:
        print(f"❌ 无法分析维度分布对比：真实标签可能不包含详细维度分数，仅包含最终等级。\n错误: {e}")
        return

    # 添加来源标签
    df_true['Source'] = 'Ground Truth'
    df_pred['Source'] = 'Prediction'
    
    # 合并用于画图
    df_combined = pd.concat([df_true, df_pred], ignore_index=True)

    print("\n" + "="*50)
    print("📉 维度级分布对比 (Dimension-wise Comparison)")
    print("="*50)
    
    # 2. 计算平均误差 (Bias Analysis)
    print("平均分对比 (Mean Score):")
    mean_compare = df_combined.groupby('Source')[dims].mean().T
    mean_compare['Delta (Pred - GT)'] = mean_compare['Prediction'] - mean_compare['Ground Truth']
    print(mean_compare)
    
    # 3. 绘图：分布重叠图 (KDE Plot) & 误差直方图
    # 我们为每个维度画两张图
    
    plt.figure(figsize=(20, 15))
    
    for i, dim in enumerate(dims):
        # --- 左图：分布对比 (KDE) ---
        plt.subplot(5, 2, i*2 + 1)
        sns.kdeplot(data=df_combined, x=dim, hue='Source', fill=True, common_norm=False, palette=["#2ecc71", "#3498db"], alpha=0.4)
        plt.title(f'{dim}: Distribution Overlap')
        plt.grid(True, linestyle='--', alpha=0.5)
        
        # --- 右图：误差分布 (Difference Histogram) ---
        plt.subplot(5, 2, i*2 + 2)
        # 计算差值
        diff = df_pred[dim] - df_true[dim]
        sns.histplot(diff, kde=True, color="#e74c3c", bins=20)
        plt.axvline(0, color='black', linestyle='--') # 0 刻度线
        plt.title(f'{dim}: Error Distribution (Pred - GT)')
        plt.xlabel('Difference (Negative = Underestimation)')
        plt.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "distribution_comparison.png")
    plt.savefig(save_path)
    print(f"\n✅ 分布对比图已保存至: {save_path}")
    print("  - 左列图：看两座‘山峰’是否重合。若蓝色(Pred)在绿色(GT)左边，说明模型打分偏低。")
    print("  - 右列图：看红柱子中心在哪里。若中心在 0 左边，说明模型倾向于低估。")
    
    
def analyze_misclassification_stats(true_scores_list, pred_scores_list):
    """
    分析误判分布详情：
    1. 混淆矩阵：每个 GT Level 被判成各个 Pred Level 的比例。
    2. 维度诊断：在特定误判类型下（如 GT4->P1），模型预测分数的均值和标准差。
    """
    print("\n" + "="*60)
    print("🔍 误判深度诊断 (Misclassification & Score Stats)")
    print("="*60)

    # 1. 构建 DataFrame
    # 确保 true_scores_list 包含 label
    try:
        # 提取 GT Label (最后一列)
        gt_labels = [item[-1] if isinstance(item, list) else int(item) for item in true_scores_list]
        
        # 提取 Pred 详细分数和 Label
        # 结构: [total, d1, d2, d3, d4, label]
        pred_data = np.array(pred_scores_list)
        
        df = pd.DataFrame(pred_data, columns=['P_Total', 'P_D1', 'P_D2', 'P_D3', 'P_D4', 'P_Label'])
        df['GT_Label'] = gt_labels
        
    except Exception as e:
        print(f"数据格式错误，无法进行详细统计: {e}")
        return

    # 2. 按真实 Level 遍历
    for gt in [1, 2, 3, 4]:
        # 获取该真实等级的所有样本
        subset_gt = df[df['GT_Label'] == gt]
        total_count = len(subset_gt)
        
        if total_count == 0:
            continue
            
        print(f"\n[Ground Truth Level {gt}] (样本总数: {total_count})")
        print("-" * 60)
        print(f"{'预测等级':<10} | {'占比':<10} | {'Count':<6} | {'维度分数均值 (Mean ± Std)':<40}")
        print("-" * 60)
        
        # 3. 遍历预测 Level
        for pred in [1, 2, 3, 4]:
            # 获取特定误判类型的样本 (例如 GT=4, Pred=1)
            subset_pred = subset_gt[subset_gt['P_Label'] == pred]
            count = len(subset_pred)
            ratio = (count / total_count) * 100
            
            if count == 0:
                continue
            
            # 标记是否为正确预测
            status = "✅" if gt == pred else "❌"
            
            # 计算各维度的均值和标准差
            # 我们关心的是：模型预测了多少分，导致它判错了？
            stats_str = []
            for dim in ['P_Total', 'P_D1', 'P_D2', 'P_D3', 'P_D4']:
                mean = subset_pred[dim].mean()
                std = subset_pred[dim].std()
                # 格式化: 12.5(±1.2)
                if np.isnan(std): std = 0.0
                stats_str.append(f"{dim.replace('P_', '')}:{mean:.1f}")
            
            # 打印一行详细信息
            # 重点展示 Total 和 D1 (内容)，其他维度简略
            score_summary = f"Total:{subset_pred['P_Total'].mean():.1f}±{subset_pred['P_Total'].std():.1f} | D1:{subset_pred['P_D1'].mean():.1f} | D2:{subset_pred['P_D2'].mean():.1f} | D3:{subset_pred['P_D3'].mean():.1f} | D4:{subset_pred['P_D4'].mean():.1f}"
            
            print(f"{status} Pred {pred:<3} | {ratio:>5.1f}%    | {count:<6} | {score_summary}")

    print("-" * 60)
    print("💡 提示: D1=Content, D4=Category. 观察误判行的分数，判断是否阈值设高了。")