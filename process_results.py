import json
from sklearn.metrics import accuracy_score, f1_score, classification_report

def baseline():
    # 读取JSON文件
    file_path = "./single_vlm_results/internvl_checkpoint.json"
    with open(file_path, "r") as f:
        data = json.load(f)

    # 提取真实标签和预测标签
    true_labels = [item["true_label"] for item in data["results"]]
    pred_labels = [item["predicted_label"] for item in data["results"]]
    domains_1 = [item["domain"] for item in data["results"]]

    # 计算准确率和F1-score
    accuracy = accuracy_score(true_labels, pred_labels)
    f1_macro = f1_score(true_labels, pred_labels, average="macro")
    f1_weighted = f1_score(true_labels, pred_labels, average="weighted")
    report = classification_report(true_labels, pred_labels, digits=4)

    # 按 domain 计算
    domain_metrics_1 = {}
    for domain in set(domains_1):
        t = [true_labels[i] for i in range(len(true_labels)) if domains_1[i] == domain]
        p = [pred_labels[i] for i in range(len(pred_labels)) if domains_1[i] == domain]
        acc = accuracy_score(t, p)
        f1_macro = f1_score(t, p, average="macro")
        f1_weighted = f1_score(t, p, average="weighted")
        domain_metrics_1[domain] = {
            "accuracy": acc,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "support": len(t)
        }

    print(f"Accuracy: {accuracy}")
    print(f"F1-score (macro): {f1_macro}")
    print(f"F1-score (weighted): {f1_weighted}")
    print("Classification Report:")
    print(report)
    print("Domain Metrics:")
    for domain, metrics in domain_metrics_1.items():
        print(f"Domain: {domain}")
        print(f"Accuracy: {metrics['accuracy']}")
        print(f"F1-score (macro): {metrics['f1_macro']}")
        print(f"F1-score (weighted): {metrics['f1_weighted']}")
        print(f"Support: {metrics['support']}")

def framework():
    import json
    from sklearn.metrics import accuracy_score, f1_score
    from collections import defaultdict

    # 读取新的 JSON 文件
    file_path = "./results/results_all_domains_internvl_doc_general_news_satellite_20250918_102702.json"
    # file_path = "./results/results_all_domains_internvl_doc_general_news_satellite_20250918_001803.json"
    # file_path = "./results/results_all_domains_internvl_doc_general_news_satellite_20250917_170441.json"
    # file_path = "./results/results_all_domains_doc_general_news_satellite_20250917_070849.json"
    # file_path = "./results/results_all_domains_doc_general_news_satellite_20250917_053918.json"
    with open(file_path, "r") as f:
        data = json.load(f)

    # 提取真实标签和预测标签
    true_labels = [item["ground_truth"] for item in data["results"]]
    pred_labels = [item["predicted_detailed_label"] for item in data["results"]]
    domains = [item["domain"] for item in data["results"]]

    # 整体计算
    overall_acc = accuracy_score(true_labels, pred_labels)
    overall_f1_macro = f1_score(true_labels, pred_labels, average="macro")
    overall_f1_weighted = f1_score(true_labels, pred_labels, average="weighted")

    # 按 domain 计算
    domain_metrics = {}
    for domain in set(domains):
        t = [true_labels[i] for i in range(len(true_labels)) if domains[i] == domain]
        p = [pred_labels[i] for i in range(len(pred_labels)) if domains[i] == domain]
        acc = accuracy_score(t, p)
        f1_macro = f1_score(t, p, average="macro")
        f1_weighted = f1_score(t, p, average="weighted")
        domain_metrics[domain] = {
            "accuracy": acc,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "support": len(t)
        }

    # overall_acc, overall_f1_macro, overall_f1_weighted, domain_metrics
    print(f"Overall Accuracy: {overall_acc}")
    print(f"Overall F1-score (macro): {overall_f1_macro}")
    print(f"Overall F1-score (weighted): {overall_f1_weighted}")
    print("Domain Metrics:")
    for domain, metrics in domain_metrics.items():
        print(f"Domain: {domain}")
        print(f"Accuracy: {metrics['accuracy']}")
        print(f"F1-score (macro): {metrics['f1_macro']}")
        print(f"F1-score (weighted): {metrics['f1_weighted']}")
        print(f"Support: {metrics['support']}")


if __name__ == "__main__":
    framework()
    # baseline()