import gradio as gr
import pandas as pd
import plotly.express as px

from project1.project1_logic import run_project1
from project2.project2_logic import run_project2


def _read_upload(file):
    # Gradio passes either a path string or a tempfile-like object.
    path = file if isinstance(file, str) else file.name
    return pd.read_csv(path)


def process_project1(file):
    if not file:
        return "❌ Upload a CSV", None, None, None, None, None, None

    result = run_project1(_read_upload(file))
    df = result["processed_df"]

    pca_plot = px.scatter(
        df, x="PC1", y="PC2", color=df["Cluster"].astype(str),
        title="PCA with K-Means Clustering",
        labels={"color": "Cluster"},
    )

    return (
        "\n".join(result["logs"]),
        result["plots"][0],
        result["plots"][1],
        pca_plot,
        result["plots"][2],
        df,
        df[["PC1", "PC2", "Cluster"]],
    )


def process_project2(file):
    if not file:
        return "❌ Upload a CSV", None, None, None, None, None

    result = run_project2(_read_upload(file))
    plots = result["plots"]
    return (
        "\n".join(result["logs"]),
        plots[0],
        plots[1],
        plots[2],
        plots[3],
        result.get("processed_df"),
    )


custom_css = """
.fade { animation: fade 0.8s ease-in-out; }
@keyframes fade { from {opacity:0; transform:translateY(10px);}
to {opacity:1; transform:translateY(0);} }
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as app:
    gr.Markdown("# 📊 Advanced Data Mining Dashboard")

    with gr.Tab("Project 1 — Cleaning, PCA & Clustering"):
        p1_file = gr.File(label="Upload CSV (e.g. data/project1_unclean.csv)")
        p1_run = gr.Button("🚀 Run Analysis")
        p1_logs = gr.Textbox(label="Logs", lines=8)

        with gr.Row():
            p1_before = gr.Plot(label="Before Cleaning", elem_classes="fade")
            p1_after = gr.Plot(label="After Cleaning", elem_classes="fade")

        with gr.Row():
            p1_variance = gr.Plot(label="Explained Variance", elem_classes="fade")
            p1_pca = gr.Plot(label="Interactive PCA", elem_classes="fade")

        p1_cleaned = gr.Dataframe(label="Cleaned Dataset")
        p1_pca_table = gr.Dataframe(label="PCA Results")

        p1_run.click(
            process_project1,
            inputs=p1_file,
            outputs=[p1_logs, p1_before, p1_after, p1_pca, p1_variance, p1_cleaned, p1_pca_table],
        )

    with gr.Tab("Project 2 — Predictive Modeling"):
        p2_file = gr.File(label="Upload CSV (e.g. data/project2_unclean.csv)")
        p2_run = gr.Button("🚀 Run Analysis")
        p2_logs = gr.Textbox(label="Logs", lines=8)

        with gr.Row():
            p2_before = gr.Plot(label="Before Cleaning", elem_classes="fade")
            p2_after = gr.Plot(label="After Cleaning", elem_classes="fade")

        with gr.Row():
            p2_cm = gr.Plot(label="Confusion Matrix", elem_classes="fade")
            p2_importance = gr.Plot(label="Feature Importance", elem_classes="fade")

        p2_cleaned = gr.Dataframe(label="Cleaned Dataset")

        p2_run.click(
            process_project2,
            inputs=p2_file,
            outputs=[p2_logs, p2_before, p2_after, p2_cm, p2_importance, p2_cleaned],
        )


if __name__ == "__main__":
    app.launch()
