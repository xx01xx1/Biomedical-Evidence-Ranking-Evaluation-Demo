"""Streamlit app for Biomedical Evidence Ranking Evaluation Demo."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_loader import load_evidence_samples, load_queries
from src.metrics import evaluate_ranking
from src.rankers import rank_evidence
from src.visualization import plot_metric_comparison, plot_score_breakdown


RANKING_METHODS = ["keyword_score", "biomedical_term_score", "hybrid_score"]


def format_method_name(method: str) -> str:
    """Convert method identifiers into readable labels."""
    return method.replace("_", " ").title()


def build_results_dataframe(ranked_items: list[dict]) -> pd.DataFrame:
    """Select columns for display in Streamlit."""
    columns = [
        "rank",
        "evidence_id",
        "title",
        "score",
        "keyword_score",
        "biomedical_term_score",
        "keywords",
        "text",
    ]
    df = pd.DataFrame(ranked_items)[columns]
    df["keywords"] = df["keywords"].apply(lambda items: ", ".join(items))
    return df


def compare_methods(query: dict, evidence_samples: list[dict], k: int) -> pd.DataFrame:
    """Evaluate every ranking method for the selected query."""
    rows = []
    for method in RANKING_METHODS:
        ranked_items = rank_evidence(query["query_text"], evidence_samples, method)
        metrics = evaluate_ranking(ranked_items, query["relevant_evidence_ids"], k=k)
        rows.append({"method": format_method_name(method), **metrics})
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(
        page_title="Biomedical Evidence Ranking Evaluation Demo",
        layout="wide",
    )

    queries = load_queries()
    evidence_samples = load_evidence_samples()

    st.title("Biomedical Evidence Ranking Evaluation Demo")
    st.caption("Educational algorithm evaluation demo for retrieval, ranking, scoring, and baseline comparison.")

    st.info(
        "This is not a clinical tool. It uses small built-in demo data to illustrate "
        "algorithm evaluation concepts for biomedical evidence ranking."
    )

    st.markdown(
        """
        This project compares lightweight ranking strategies for biomedical research questions
        related to neuropathic pain, microglia, molecular target discovery, lysosomal dysfunction,
        neuroinflammation, and neuron-glia signaling.
        """
    )

    with st.sidebar:
        st.header("Controls")
        query_labels = {
            f"{query['query_id']} - {query['query_text']}": query for query in queries
        }
        selected_query_label = st.selectbox("Select query", list(query_labels.keys()))
        selected_query = query_labels[selected_query_label]

        selected_method = st.selectbox(
            "Select ranking method",
            RANKING_METHODS,
            format_func=format_method_name,
            index=2,
        )
        k = st.slider("K for Precision@K and Recall@K", min_value=3, max_value=10, value=5)

    ranked_items = rank_evidence(
        selected_query["query_text"],
        evidence_samples,
        selected_method,
    )
    results_df = build_results_dataframe(ranked_items)
    metrics = evaluate_ranking(ranked_items, selected_query["relevant_evidence_ids"], k=k)
    comparison_df = compare_methods(selected_query, evidence_samples, k=k)

    st.subheader("Selected Research Query")
    st.write(selected_query["query_text"])
    st.write("Relevant evidence IDs in the demo ground truth:")
    st.code(", ".join(selected_query["relevant_evidence_ids"]))

    metric_columns = st.columns(len(metrics))
    for column, (metric_name, metric_value) in zip(metric_columns, metrics.items()):
        column.metric(metric_name, metric_value)

    st.subheader("Ranking Results")
    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "text": st.column_config.TextColumn("Evidence text", width="large"),
            "keywords": st.column_config.TextColumn("Keywords", width="medium"),
        },
    )

    st.subheader("Ranking Method Comparison")
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    st.pyplot(plot_metric_comparison(comparison_df))

    st.subheader("Evidence Score Breakdown")
    st.pyplot(plot_score_breakdown(results_df, top_n=10))

    with st.expander("How the ranking methods work"):
        st.markdown(
            """
            - **Keyword score**: measures normalized token overlap between query and evidence.
            - **Biomedical term score**: gives higher weight to domain terms such as microglia,
              cytokines, lysosomal dysfunction, autophagy, chemokines, and molecular targets.
            - **Hybrid score**: combines keyword score and biomedical term score with a weighted sum.
            """
        )


if __name__ == "__main__":
    main()
