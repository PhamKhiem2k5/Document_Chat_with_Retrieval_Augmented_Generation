import numpy as np
import pandas as pd

from eval.evaluate import summarize_results

CSV_PATH = "eval/results_comparison.csv"
CHART_PATH = "eval/metrics_comparison.png"

REQUIRED_COLUMNS = {
    "id",
    "pdf_file",
    "question",
    "gold_answer",
    "base_answer",
    "base_recall@3",
    "base_recall@5",
    "base_f1",
    "base_hallucination",
    "main_answer",
    "main_recall@3",
    "main_recall@5",
    "main_f1",
    "main_hallucination",
}


def main():
  df = pd.read_csv(CSV_PATH)
  missing = REQUIRED_COLUMNS - set(df.columns)
  if missing:
    raise ValueError(
        f"Thiếu cột {sorted(missing)} trong {CSV_PATH}. Hãy chạy lại:"
        " python -m eval.evaluate"
    )

  summary = summarize_results(df)
  metrics = summary["Metric"].tolist()
  base_scores = summary["Baseline (No Reranker)"].tolist()
  main_scores = summary["Main Model (With Reranker)"].tolist()

  print("\n================ BẢNG KẾT QUẢ CHÍNH THỨC ================")
  print(summary.to_string(index=False))

  both_hit = int(((df["base_recall@3"] == 1) & (df["main_recall@3"] == 1)).sum())
  main_only = int(
      ((df["base_recall@3"] == 0) & (df["main_recall@3"] == 1)).sum()
  )
  base_only = int(
      ((df["base_recall@3"] == 1) & (df["main_recall@3"] == 0)).sum()
  )
  both_miss = int(
      ((df["base_recall@3"] == 0) & (df["main_recall@3"] == 0)).sum()
  )
  base_refusals = int(
      df["base_answer"].fillna("").str.contains("cannot find the answer", case=False).sum()
  )
  main_refusals = int(
      df["main_answer"].fillna("").str.contains("cannot find the answer", case=False).sum()
  )

  print("\n--- PHÂN TÍCH TRUY XUẤT & TỪ CHỐI (50 CÂU HỎI) ---")
  print(f"Cả hai Recall@3=1 : {both_hit}/50")
  print(f"Reranker cứu (Base=0, Main=1): {main_only}/50")
  print(f"Baseline hơn (Base=1, Main=0): {base_only}/50")
  print(f"Cả hai Recall@3=0 : {both_miss}/50")
  print(f"Số lần từ chối trả lời: Baseline={base_refusals}, Main={main_refusals}")

  try:
    import matplotlib.pyplot as plt

    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.8))
    rects1 = ax.bar(
        x - width / 2,
        base_scores,
        width,
        label="Baseline (No Reranker)",
        color="#64748b",
    )
    rects2 = ax.bar(
        x + width / 2,
        main_scores,
        width,
        label="Main Model (With Reranker)",
        color="#2563eb",
    )

    ax.set_ylabel("Percentage (%)")
    ax.set_title("RAG Performance Comparison on 50 QASPER Test Questions")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, max(max(base_scores), max(main_scores)) + 15)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for rect in rects1 + rects2:
      h = rect.get_height()
      ax.annotate(
          f"{h:.1f}%",
          xy=(rect.get_x() + rect.get_width() / 2, h),
          xytext=(0, 3),
          textcoords="offset points",
          ha="center",
          va="bottom",
          fontsize=9,
      )

    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=300)
    plt.close(fig)
    print(f"\nĐã xuất biểu đồ báo cáo tại: {CHART_PATH}")
  except ImportError:
    print(
        "\n(Gợi ý: Chạy 'pip install matplotlib' rồi chạy lại script này để"
        " tự động xuất ảnh biểu đồ.)"
    )

  print("\n--- VÍ DỤ 1: RERANKER CỨU THÀNH CÔNG (Baseline sai, Main đúng) ---")
  wins = df[(df["base_recall@3"] == 0) & (df["main_recall@3"] == 1)].head(3)
  for _, r in wins.iterrows():
    print(
        f"• [Q{r['id']}] {r['question']}\n  Gold: {r['gold_answer']}\n  Base:"
        f" {r['base_answer']}\n  Main: {r['main_answer']}\n"
    )

  print("--- VÍ DỤ 2: CÁC CA THẤT BẠI (Dùng cho Error Analysis) ---")
  fails = df[(df["main_recall@3"] == 0) | (df["main_f1"] == 0)].head(3)
  for _, r in fails.iterrows():
    print(
        f"• [Q{r['id']}] {r['question']}\n  Gold: {r['gold_answer']}\n  Main:"
        f" {r['main_answer']} (Recall@3={r['main_recall@3']},"
        f" F1={r['main_f1']})\n"
    )


if __name__ == "__main__":
  main()
