import matplotlib.pyplot as plt
import numpy as np

def contrast_sota():
    # Methods and results
    methods = ["MiRAGe", "HAMMER", "Ours"]

    # Accuracy values by domain
    acc_general = [0.675, 0.517, 0.7125]
    acc_news    = [0.580, 0.489, 0.582]
    acc_sat     = [0.677, 0.524, 0.704]
    acc_doc     = [0.645, 0.498, 0.611]
    acc_avg     = [0.644, 0.507, 0.632]

    # Set up plot
    x = np.arange(len(methods))  
    width = 0.15  

    fig, ax = plt.subplots(figsize=(10,6))

    rects1 = ax.bar(x - 2*width, acc_general, width, label='General')
    rects2 = ax.bar(x - width, acc_news, width, label='News')
    rects3 = ax.bar(x, acc_sat, width, label='Satellite')
    rects4 = ax.bar(x + width, acc_doc, width, label='Doc')
    rects5 = ax.bar(x + 2*width, acc_avg, width, label='Avg')

    # Add labels and formatting
    ax.set_ylabel('Accuracy')
    ax.set_title('Comparison of SOTA Methods Accuracy Across Domains')
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend()

    plt.ylim(0, 0.85)
    plt.grid(axis='y', linestyle='--', alpha=0.6)

    plt.tight_layout()
    # plt.show()

    # 保存图片
    plt.savefig('accuracy_comparison_sota.png', dpi=300)

def contrast_baseline():
    # Methods and results
    methods = ["Qwen2.5-VL", "InternVL", "LLaVA", "Ours"]

    # Accuracy values by domain
    acc_general = [0.738, 0.586, 0.718, 0.7125]
    acc_news    = [0.409, 0.493, 0.770, 0.582]
    acc_sat     = [0.676, 0.480, 0.786, 0.704]
    acc_doc     = [0.738, 0.689, 0.736, 0.611]
    acc_avg     = [0.640, 0.547, 0.755, 0.632]

    # Set up plot
    x = np.arange(len(methods))  
    width = 0.15  

    fig, ax = plt.subplots(figsize=(10,6))

    rects1 = ax.bar(x - 2*width, acc_general, width, label='General')
    rects2 = ax.bar(x - width, acc_news, width, label='News')
    rects3 = ax.bar(x, acc_sat, width, label='Satellite')
    rects4 = ax.bar(x + width, acc_doc, width, label='Doc')
    rects5 = ax.bar(x + 2*width, acc_avg, width, label='Avg')

    # Add labels and formatting
    ax.set_ylabel('Accuracy')
    ax.set_title('Comparison of Single VLMs Accuracy Across Domains')
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend()

    plt.ylim(0, 0.85)
    plt.grid(axis='y', linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()

    # 保存图片
    plt.savefig('accuracy_comparison_baseline.png', dpi=300)

if __name__=="__main__":
    # contrast_sota()
    contrast_baseline()