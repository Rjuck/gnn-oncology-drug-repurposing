import matplotlib.pyplot as plt
import polars as pl
from pathlib import Path

# %%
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

# %% PLOT HISTORY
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
# %%
