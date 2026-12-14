import pandas as pd
import numpy as np
import polars as pl

from pathlib import Path
import matplotlib.pyplot as plt

def stampa_statistiche(g, etype_target, sub_edges_df=None, rel_name="INDICATION", save_results="/results"):
    """
    Numeri per la slide 'Dataset e sottografo'.
    g            : grafo DGL del sottografo (con gli archi inversi già aggiunti)
    etype_target : ('DRG', 'INDICATION', 'DIS')
    sub_edges_df : (opzionale) DataFrame polars degli archi PRIMA di costruire il grafo,
                   con colonne from / to / relation (adatta i nomi se nel notebook sono diversi)
    """
    print("=== NODI PER TIPO ===")
    for n_type in g.ntypes:
        print(f"{n_type:>6}: {g.num_nodes(n_type):>10,}")

    print("\n=== ARCHI PER RELAZIONE (escludi quelli '_inverse' dalla slide) ===")
    for e_type in g.canonical_etypes:
        print(f"{str(e_type):<45} {g.num_edges(e_type):>10,}")
    print(f"\nTotale nodi: {sum(g.num_nodes(nt) for nt in g.ntypes):,}")
    print(f"Totale archi (con inversi): {g.num_edges():,}")

    print(f"\nArchi target {etype_target}: {g.num_edges(etype_target):,}")

    if sub_edges_df is not None:
        ind = sub_edges_df.filter(pl.col("relation") == rel_name)
        n_prima = ind.height
        n_dopo = ind.unique(subset=["from", "to", "relation"]).height
        print(f"\n{rel_name} prima di unique: {n_prima:,} | dopo unique: {n_dopo:,} | duplicati: {n_prima - n_dopo:,}")

def plot_history(history, save_graph=True, model_name='', seed=None, lr=None, h_dim=None, save_folder='' ):
    fig, ax1 = plt.subplots(figsize=(10, 5))

    # --- ASSE SINISTRO: CURVA DELLA LOSS ---
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Train Loss', color='blue', fontsize=11)
    line1 = ax1.plot(
        history['epochs'], history['train_loss'],
        color='blue', marker='o', linewidth=2, label='Train Loss'
    )
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.grid(True, linestyle='--', alpha=0.5)

    # --- ASSE DESTRO: METRICHE DI VALIDAZIONE (0 - 1) ---
    ax2 = ax1.twinx()
    ax2.set_ylabel('Validation Metrics', color='black', fontsize=11)
    
    # 1. Val AUC-ROC (Verde, cerchio)
    line2 = ax2.plot(
        history['epochs'], history['val_auc'],
        color='green', marker='o', linewidth=2, label='Val AUC-ROC'
    )
    
    # 2. Val MRR (Arancione, quadrato)
    line3 = ax2.plot(
        history['epochs'], history['val_mrr'],
        color='darkorange', marker='s', linewidth=2, label='Val MRR'
    )
    
    # 3. Val Hits@10 (Rosso / Cremisi, triangolo)
    line4 = ax2.plot(
        history['epochs'], history['val_hits@10'],
        color='crimson', marker='^', linewidth=2, label='Val Hits@10'
    )
    
    ax2.set_ylim(0.0, 1.05)
    ax2.tick_params(axis='y', labelcolor='black')

    # --- LEGENDA UNIFICATA ---
    lines = line1 + line2 + line3 + line4
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right', framealpha=0.9)

    plt.title(f'{model_name} Training & Validation Metrics Overview', fontsize=13, fontweight='bold', pad=15)
    fig.tight_layout()
    plt.show()

    path = str(Path(save_folder) / f"{model_name}_seed{seed}_lr{lr}_embdimension{h_dim}.png")
    if save_graph:
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 300
})

MODEL_ORDER = [
    "rgcn", "sage", "rgat", "distmult",
    "transr", "transr2_2", "transr2_2_filtered",
    "transr2_50", "transr2_50_filtered",
    "popularity", "random"
]

DISPLAY_NAMES = {
    "rgcn": "R-GCN",
    "sage": "GraphSAGE",
    "rgat": "R-GAT",
    "distmult": "DistMult",
    "transr": "TransR",
    "transr2_2": "TransR2 (w=2)",
    "transr2_2_filtered": "TransR2 (w=2, filt)",
    "transr2_50": "TransR2 (w=50)",
    "transr2_50_filtered": "TransR2 (w=50, filt)",
    "popularity": "Popularity",
    "random": "Random"
}

METRICS = ["mrr", "hits@1", "hits@3", "hits@10"]
METRIC_LABELS = ["MRR", "Hits@1", "Hits@3", "Hits@10"]


# ==============================================================================
# 1. AGGREGATE TABLE (MEDIA ± STD. DEV. ON 5 SEED)
# ==============================================================================
def build_summary_table(csv_path, out_dir):
    df = pd.read_csv(csv_path)
    cols = ["mrr", "mean_rank", "hits@1", "hits@3", "hits@10"]

    grouped = df.groupby("model")[cols].agg(["mean", "std"])
    grouped = grouped.reindex([m for m in MODEL_ORDER if m in grouped.index])

    # Formatted table
    formatted = pd.DataFrame(index=[DISPLAY_NAMES.get(m, m) for m in grouped.index])
    for col in cols:
        if col == "mean_rank":
            formatted["Mean Rank"] = [
                f"{m:.2f} ± {s:.2f}" for m, s in zip(grouped[(col, "mean")], grouped[(col, "std")])
            ]
        else:
            label = col.upper() if col == "mrr" else col.replace("hits@", "Hits@")
            formatted[label] = [
                f"{m:.3f} ± {s:.3f}" for m, s in zip(grouped[(col, "mean")], grouped[(col, "std")])
            ]

    formatted.to_csv(Path(out_dir) / "summary_table_report.csv")
    print("\n=== DATA TABLE (Markdown) ===\n")
    print(formatted.to_markdown())
    return grouped


# ==============================================================================
# 2. FIRST GRAPH: GENERAL COMPARISON BETWEEN ALL MODELS AND BASELINE
# ==============================================================================
def plot_all_models(grouped, out_dir):
    models = list(grouped.index)
    labels = [DISPLAY_NAMES.get(m, m) for m in models]
    x = np.arange(len(models))
    width = 0.2

    fig, ax = plt.subplots(figsize=(13, 5.2))
    colors = ["#2b5c8f", "#4a90e2", "#7bb3f0", "#b3d4fc"]

    for idx, (metric, m_label, color) in enumerate(zip(METRICS, METRIC_LABELS, colors)):
        means = grouped[(metric, "mean")].values
        stds = grouped[(metric, "std")].values
        offset = (idx - 1.5) * width
        ax.bar(
            x + offset, means, width,
            yerr=stds, capsize=3, error_kw={"elinewidth": 1, "alpha": 0.8},
            label=m_label, color=color, edgecolor="white", linewidth=0.5
        )

    # Separatore visivo tra modelli neurali/KG e baseline non parametriche
    if "popularity" in models:
        sep_idx = models.index("popularity") - 0.5
        ax.axvline(sep_idx, color="gray", linestyle="--", linewidth=1, alpha=0.7)

    ax.set_ylabel("Score (Media ± Dev. Std. su 5 seed)")
    ax.set_title("Performance comparison of Link Prediction (Test Set)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True, ncol=4, loc="upper right")

    plt.tight_layout()
    plt.savefig(Path(out_dir) / "fig1_all_models_comparison.png", dpi=300)
    plt.close()


# ==============================================================================
# 3. SECONDA GRAPH: ABLATION STUDY TRANSR VS TRANSR2
# ==============================================================================
def plot_transr_ablation(grouped, out_dir):
    transr_models = [
        "transr", "transr2_2", "transr2_2_filtered",
        "transr2_50", "transr2_50_filtered"
    ]
    sub = grouped.reindex([m for m in transr_models if m in grouped.index])
    labels = [DISPLAY_NAMES[m] for m in sub.index]
    x = np.arange(len(sub))
    width = 0.19

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    colors = ["#1f4e78", "#2e75b6", "#5b9bd5", "#9dc3e6"]

    for idx, (metric, m_label, color) in enumerate(zip(METRICS, METRIC_LABELS, colors)):
        means = sub[(metric, "mean")].values
        stds = sub[(metric, "std")].values
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset, means, width,
            yerr=stds, capsize=3, error_kw={"elinewidth": 1},
            label=m_label, color=color, edgecolor="white"
        )
        # Valori sopra le barre MRR e Hits@1 per lettura rapida
        if metric in ("mrr", "hits@1"):
            for bar, mean in zip(bars, means):
                ax.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{mean:.2f}", ha="center", va="bottom", fontsize=7.5
                )

    ax.set_ylabel("Score (Media ± Dev. Std.)")
    ax.set_title("Ablation Study TransR: auxiliary relations effect, filter and weight")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True, ncol=4, loc="upper left")

    plt.tight_layout()
    plt.savefig(Path(out_dir) / "fig2_transr_ablation.png", dpi=300)
    plt.close()


# ==============================================================================
# 4. THIRD GRAPH: TRAINING LOSS AND VALIDATION MRR CURVES
# ==============================================================================
def plot_learning_curves(histories, models_to_plot, out_dir):
    """
    histories: dict {model_name: [hist_seed_0, hist_seed_1, ...]}
    models_to_plot: list of models to compare (ex. the best of the family)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    for model in models_to_plot:
        if model not in histories or len(histories[model]) == 0:
            continue

        # Epoch alinment to manage early stopping in different epochs
        dfs = []
        for seed_idx, h in enumerate(histories[model]):
            dfs.append(pd.DataFrame({
                "epoch": h["epochs"],
                "train_loss": h["train_loss"],
                "val_mrr": h["val_mrr"]
            }))
        merged = pd.concat(dfs).groupby("epoch").agg(["mean", "std"]).reset_index()
        epochs = merged["epoch"].values
        label = DISPLAY_NAMES.get(model, model)

        # Pannel 1: Training Loss
        ax1.set_yscale("log")
        loss_mean = merged[("train_loss", "mean")].values
        loss_std = merged[("train_loss", "std")].fillna(0).values
        line = ax1.plot(epochs, loss_mean, label=label, linewidth=1.8)[0]
        ax1.fill_between(epochs, loss_mean - loss_std, loss_mean + loss_std,
                         color=line.get_color(), alpha=0.15)

        # Pannel 2: Validation MRR
        mrr_mean = merged[("val_mrr", "mean")].values
        mrr_std = merged[("val_mrr", "std")].fillna(0).values
        ax2.plot(epochs, mrr_mean, label=label, color=line.get_color(), linewidth=1.8)
        ax2.fill_between(epochs, mrr_mean - mrr_std, mrr_mean + mrr_std,
                         color=line.get_color(), alpha=0.15)

    ax1.set_title("Training Loss Trend")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss (log scale)")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.set_title("Validation MRR Trend")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation MRR")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(frameon=True, loc="best")

    plt.tight_layout()
    plt.savefig(Path(out_dir) / "fig3_learning_curves.png", dpi=300)
    plt.close()
