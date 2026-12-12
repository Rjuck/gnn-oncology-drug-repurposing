# %%
import copy

import polars as pl
import optimuskg
import json
import networkx as nx

import random
import numpy as np

import dgl
import dgl.nn as dglnn
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

# %% OTTENIMENTO GRAFO
def create_polars_direct_graph():
    # 1 -> Ottenimento dataset OptimusKG ed estrazione dei dati per creare il grafo diretto con Polars
    nodes_df, edges_df = optimuskg.load_graph(lcc=True)

    # 2 -> ispezione delle colonne per la mappatura del grafo diretto
    print(nodes_df.head(2))
    print(edges_df.head(2))

    # 3 -> validazione delle tipologie di nodi e relazioni necessarie al flow
    # target_node_types = ["disease", "drug", "gene/protein"]
    available_node_types = nodes_df["label"].unique().to_list()
    print(f"Tipologie di nodi disponibili in OptimusKG: {available_node_types}")

    return nodes_df, edges_df

# %% SOTTOGRAFO TARGET
def extract_properties(nodes_DIS):
    data_list = [json.loads(x) for x in nodes_DIS['properties']]
    # Converto da json a dataframe tutte le proprietà dei nodi di tipo DIS
    properties_df = pl.from_dicts(data_list, infer_schema_length=None)

    return properties_df

def extract_target_subgraph(nodes_df: pl.DataFrame, edges_df: pl.DataFrame, strict_target: str, general_target: str, search_df=None, to_print=False):
    if search_df is None: # Se il metodo si era interrotto per un check sul df allora salta questo punto --> df già presente
        # 1 -> Identifichiamo ID dei nodi relativi al target

        # Ottengo nodi DIS
        nodes_DIS = nodes_df.filter(nodes_df['label']=='DIS')

        # Ottengo proprietà dei nodi DIS
        properties_df = extract_properties(nodes_DIS)

        # unisco per collegare nome -> id
        full_df = nodes_DIS.with_row_index().join(properties_df.with_row_index(), on="index")

        # Ricerco il target nel nuovo df unito
        search_df = full_df.filter(pl.col("name").str.to_lowercase().str.contains(strict_target))

        # se vuoto il risultato forse nome intero errato (?) --> allora necessita più controlli una volta ritornato
        if search_df.height == 0:
            search_df = full_df.filter(
                (pl.col("name").str.to_lowercase().str.contains(general_target))
            )
            # print("Necessità di controllo")
            # return search_df

    if search_df.height == 0:
        raise ValueError(
            f"No DIS node found for strict_target='{strict_target}' "
            f"or general_target='{general_target}'."
        )
    print("DIS node found:")
    print(search_df.select(["id", "name", "sources"]))


    sub_nodes_df = pl.DataFrame()
    sub_edges_df = pl.DataFrame()

    for target_tumor_id, target_tumor_name in search_df[['id', 'name']].unique().iter_rows():
        print(f"\n-> Target tumor selected in this iteration: {target_tumor_name} (ID: {target_tumor_id})")

        # 2 -> Estrazione archi a 1-hop dal target (identifica geni e proteine associate al target e farmaci già usati)
        direct_tumor_edges = edges_df.filter(
            (pl.col("from") == target_tumor_id) | (pl.col("to") == target_tumor_id)
        )

        # Otteniamo tutti gli ID dei nodi adiacenti
        nodes_1_hop = pl.concat([
            direct_tumor_edges["from"],
            direct_tumor_edges["to"]
        ]).unique().to_list()

        # nella lista inseriamo anche il nodo stesso del target
        if target_tumor_id not in nodes_1_hop:
            nodes_1_hop.append(target_tumor_id)

        # 3 -> Estrazione archi a 2-hop dal target (disease -> gene, disease -> drug, drug -> gene, gene -> gene)
        act_sub_edges_df = edges_df.filter(
            pl.col("from").is_in(nodes_1_hop) & pl.col("to").is_in(nodes_1_hop)
        )
    
        sub_edges_df = pl.concat([sub_edges_df, act_sub_edges_df])
    
    if to_print:
        return sub_nodes_df, sub_edges_df # <- per avere tutti i subedges duplicati
    
    # Elimino archi duplicati così da evitare data leakage
    sub_edges_df = sub_edges_df.unique(subset=["from", "to", "relation"])

    # 4 -> Ricostruzione del DF con i nodi e le connessioni di interesse
    all_sub_node_ids = pl.concat([
        sub_edges_df["from"],
        sub_edges_df["to"]
    ]).unique()

    act_sub_nodes_df = nodes_df.filter(pl.col("id").is_in(all_sub_node_ids.implode()))
    sub_nodes_df = pl.concat([sub_nodes_df, act_sub_nodes_df])
    return sub_nodes_df, sub_edges_df

# %% COSTRUZIONE GRAFO DGL
# 1 -> Costruzione dell'heterograph in DGL
def build_dgl_subgraph(sub_nodes_df: pl.DataFrame, sub_edges_df: pl.DataFrame):
    # 1.1 -> Creazione indici continui [0, N-1] divisi per tipo di nodo
    node_types = sub_nodes_df['label'].unique().to_list()   # Prendo la lista dei tipi dei nodi
    mappings = {}
    num_nodes_dict = {}

    # Creo dizionario con chiave il tipo dei nodi del dizionario e come valore un altro dizionario (key: id, valore: indice del unique_ids in cui si trova id)
    for node_type in node_types:
        # ottengo lista di id dei nodi di tipo node_type
        unique_ids = sub_nodes_df.filter(pl.col("label") == node_type)["id"].unique().to_list()
        # dictionary comprehension per mappare tipo di nodo -> id + indice in unique_ids
        mappings[node_type] = {str_id: idx for idx, str_id in enumerate(unique_ids)}
        # tengo traccia del numero di nodi di un determinato tipo
        num_nodes_dict[node_type] = len(unique_ids)
        print(f" - Mappati {len(unique_ids)} nodi per il tipo '{node_type}'")

    # 1.2 -> Associazione a ogni arco il VERO tipo del nodo 'from' e del nodo 'to'
    # Ottengo tipi dei nodi in from
    edges_with_from_type = sub_edges_df.join(
        # alias: rinonima temporaneamente il campo 
        sub_nodes_df.select([pl.col("id").alias("from"), pl.col("label").alias("from_type")]),
        on="from",
        how="inner")
    
    # Ottengo tipi dei nodi in to
    edges_with_to_types = edges_with_from_type.join(
        sub_nodes_df.select([pl.col("id").alias("to"), pl.col("label").alias("to_type")]),
        on="to",
        how="inner")

    # 1.3 -> Popolamento del grafo DGL raggruppando per (from_type, relation, to_type)
    graph_data = {}

    # TODO: non considera il fatto che potrebbero esserci dei conflitti: più tipi di relazioni, è quindi da valutare se occorre considerare in relazione al contesto
    grouped = edges_with_to_types.group_by(["from_type", "relation", "to_type"])

    # Ciclo su ogni tripla per associare edge a nodi
    for (from_node_type, rel, to_node_type), rel_df in grouped:
        # Ottengo informazioni sui nodi di interesse legati dall'arco
        from_node_indices = [mappings[from_node_type][source] for source in rel_df["from"].to_list()]
        to_node_indices = [mappings[to_node_type][dest] for dest in rel_df["to"].to_list()]

        # Creo tensori topologici per definire la struttura del grafo
        from_node_tensor = torch.tensor(from_node_indices, dtype=torch.int64)
        to_node_tensor = torch.tensor(to_node_indices, dtype=torch.int64)

        # Relazione diretta
        graph_data[(from_node_type, rel, to_node_type)] = (from_node_tensor, to_node_tensor)

        # Relazione inversa
        graph_data[(to_node_type, f"{rel}_inverse", from_node_type)] = (to_node_tensor, from_node_tensor)

    # Creazione del grafo eterogeneo nativo DGL
    g = dgl.heterograph(graph_data, num_nodes_dict=num_nodes_dict)
    
    print(f"\n[SUCCESSO] Grafo DGL Inizializzato:\n{g}")
    return g, mappings

# %% NEGATIVE SAMPLING
"""
g_full      : grafo COMPLETO, serve solo a conoscere tutti i dati reali
etype       : tripla canonica ('DRG', 'INDICATION', 'DIS')
dst_anchor  : malattie degli archi reali, tenute fisse
"""
def generate_negative_samples(g_full, etype, dst_anchor, num_neg_per_pos=1, max_tries=10):
    # Scompongo relazione vera e ottengo il tipo dei nodi nella relazione
    src_type, rel, dst_type = etype
    # Ottengo numero di nodi src e nodi dst
    n_src, n_dst = g_full.num_nodes(src_type), g_full.num_nodes(dst_type)

    # Individua gli id dei nodi con la relazione di tipo rel noti (sia di train che di val)
    src_true, dst_true = g_full.edges(etype=etype)
    # pos_codes = vettore contenente il valore per ogni relazione reale (src*n_nodi+dst) così ottengo il numero di reali noti
    pos_codes = src_true * n_dst + dst_true

    # Creo un tensore con num_neg_per_pos di valori falsi
    neg_dst = dst_anchor.repeat_interleave(num_neg_per_pos)     # malattia fissa 
    # Creo tensore 1D (neg_dst.shape) con valori randomici da 0 a n_src-1 che indicano gli indici dei farmaci casuali
    neg_src = torch.randint(0, n_src, neg_dst.shape)            # farmaco casuale

    for _ in range(max_tries):
        # funzione che ritorna un tensore booleano che contiene TRUE dove i valori sono uguali e false altrimenti
        bad = torch.isin(neg_src * n_dst + neg_dst, pos_codes)  
        # Se non c'è alcun TRUE allora vuol dire che non ci sono sovrapposizione di DIS -> DRG false con quelli reali
        if not bad.any():
            break
        # Se ce ne sono --> vado a sostituire in posizione bad (dove ci sono i TRUE) con altri valori randomici
        neg_src[bad] = torch.randint(0, n_src, (int(bad.sum()),))
    
    return neg_src, neg_dst

# %% SPLIT train / val / test
"""
g               : full graph
etype_target    : relation target
val_frac        : frazione di nodi per la validazione
test_frac       : frazione di nodi per il testing
"""
def train_test_split(g, etype_target, val_frac=0.1, test_frac=0.1):
    print("\n=== [FASE DI VALIDAZIONE] Split degli Archi e Training ===")

    src_type, rel, dst_type = etype_target
    inverse = (dst_type, f"{rel}_inverse", src_type)

    # 1 -> Estrazione degli archi reali della relazione target
    src_all, dst_all = g.edges(etype=rel)
    n_total = len(src_all)
    perm = torch.randperm(n_total)
    
    # calcolo numero divisione dei nodi
    n_val = max(1, int(n_total * val_frac)) if val_frac > 0 else 0
    n_test = max(1, int(n_total * test_frac)) if test_frac > 0 else 0 
    val_ids = perm[:n_val]
    test_ids = perm[n_val:n_val + n_test]
    held = torch.cat([val_ids, test_ids])   # tensore con tutti gli id degli archi scelti per validation e test set

    # Ottiene grafo di training pulito dalle relazioni per la validazione ed il test
    train_g = dgl.remove_edges(g, held, etype=etype_target)
    train_g = dgl.remove_edges(train_g, held, etype=inverse) 

    print(f"-> Archi totali: {n_total} | Train ({100-val_frac*100-test_frac*100}%): {n_total-len(held)} | Val ({val_frac*100}%): {n_val} | Test ({test_frac*100}%): {n_test}")
    
    return (train_g, (src_all[val_ids], dst_all[val_ids]), (src_all[test_ids], dst_all[test_ids]))

# %%
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dgl.seed(seed)