
from dataset_and_negatives.datasets_and_negatives_fixed import *
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.RGCN_model import *
from module_for_graph import *
from models.model_manager import *

"""
sup_frac : frazione degli archi di train usata come supervisione in ogni epoca; questi archi vengono
               rimossi dal message passing di quell'epoca (così il modello non "vede" l'arco che deve predire).
               Metti 1.0 per disattivare (supervisione su tutti gli archi, tutti presenti nel grafo).
patience : numero di valutazioni consecutive senza miglioramento dell'MRR prima di fermarsi.
""" 
def train_pipeline(g, mappings, etype_target, model_name, saved=True, split_path="", negatives_path=None, num_epochs=300, lr=0.01, h_dim=64, dropout=0.2,
                    num_neg_per_pos=1, edge_hide_frac=0.5, val_frac=0.1, test_frac=0.1,
                    eval_every=0.5, patience=10, weight_decay=1e-5):
    
    src_type, rel, dst_type = etype_target
    inv = (dst_type, f"{rel}_inverse", src_type)

    print("\n=== [SPLIT] ===")
    if not saved:
        train_g, val_edges, test_edges = train_test_split(g, etype_target, val_frac, test_frac)
    else:
        split = load_file(split_path)
        map_DGL_split = to_dgl_ids(split, mappings)
        val_edges  = (map_DGL_split['val']['src'],  map_DGL_split['val']['dst'])
        test_edges = (map_DGL_split['test']['src'], map_DGL_split['test']['dst'])
        train_g = create_train_subgraph(g, map_DGL_split, etype_target)

    print("\n=== [TRAINING] ===")
    encoder= build_model(model_name, train_g, h_dim, dropout)
    decoder = decoder = DistMultDecoder(h_dim)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()                

    train_src_tensor_edges, train_dst_tensor_edges = train_g.edges(etype=etype_target)
    
    print("########## TEST ##########")
    print(train_g.num_edges(etype_target))
    print(len(train_src_tensor_edges))

    n_edges_train = len(train_src_tensor_edges)

    history = {'epochs': [], 'train_loss': [], 'val_auc': [], 'val_mrr': [], 'val_hits@10': []}
    best_mrr, best_state, bad_evals = -1.0, None, 0
    if negatives_path:
        negatives, seed, k = load_negatives(negatives_path, mappings)
    else:
        negatives = None

    for epoch in range(1, num_epochs+1):
        encoder.train()
        decoder.train()

        # --- grafo per il message passing + positivi di supervisione ---
        if edge_hide_frac < 1.0:
            ids_to_hide = torch.randperm(n_edges_train)[:max(1, int(n_edges_train * edge_hide_frac))]
            g_mp = dgl.remove_edges(train_g, ids_to_hide, etype=etype_target)
            g_mp = dgl.remove_edges(g_mp, ids_to_hide, etype=inv)
            # Ottengo id dei nodi target
            src_pos_id, dst_pos_id = train_src_tensor_edges[ids_to_hide], train_dst_tensor_edges[ids_to_hide]
        else:
            g_mp, src_pos, dst_pos = train_g, train_src_tensor_edges, train_dst_tensor_edges

        # Forward --> Calcolo embedding
        emb = encoder(g_mp)
        # decoder --> calcola punteggi numerici per negative e positive samples
        pos_scores = decoder(emb[src_type][src_pos_id], emb[dst_type][dst_pos_id])

        # Generate random negatives to train the model
        neg_src, neg_dst = generate_negative_samples(g, etype_target, dst_pos_id, num_neg_per_pos)     # potrebbe essere utile cambiare g con train_g, da valutare

        neg_scores = decoder(emb[src_type][neg_src], emb[dst_type][neg_dst])

        # Backward
        logits = torch.cat([pos_scores, neg_scores])
        labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
        loss = criterion(logits, labels)

        # azzera i gradienti calcolati nell'interazione precedente
        optimizer.zero_grad()
        # calcola gradienti facendo scorrere la loss all'indietro
        loss.backward()
        # prende i gradienti calcolati e aggiorna sia i pesi dei layer che gli embedding iniziali secondo il learning rate
        optimizer.step()

        # --- validazione: message passing su train_g ---
        if epoch == 1 or epoch % eval_every == 0:
            if negatives_path:
                metrics = evaluate_model(encoder, decoder, train_g, g, etype_target, val_edges, negatives['val']) 
            else:
                metrics = evaluate_model(encoder, decoder, train_g, g, etype_target, val_edges)
            history['epochs'].append(epoch)
            history['train_loss'].append(loss.item())
            history['val_auc'].append(metrics['auc'])
            history['val_mrr'].append(metrics['mrr'])
            history['val_hits@10'].append(metrics['hits@10'])
            print(f"Epoca {epoch:03d} | Loss {loss.item():.4f} | Val AUC {metrics['auc']:.4f} | "
                  f"MRR {metrics['mrr']:.4f} | Hits@1 {metrics['hits@1']:.3f} | Hits@10 {metrics['hits@10']:.3f}")

            if metrics['mrr'] > best_mrr:
                best_mrr, bad_evals = metrics['mrr'], 0
                best_state = (copy.deepcopy(encoder.state_dict()), copy.deepcopy(decoder.state_dict()))
            else:
                bad_evals += 1
                if bad_evals >= patience:
                    print(f"Early stopping all'epoca {epoch} (miglior MRR val: {best_mrr:.4f})")
                    break
        
    # --- ripristino del modello migliore e valutazione finale sul test ---
    if best_state is not None:
        encoder.load_state_dict(best_state[0])
        decoder.load_state_dict(best_state[1])

    if len(test_edges[0]) > 0:
        if negatives:
            test_m = evaluate_model(encoder, decoder, train_g, g, etype_target, test_edges, negatives['test'])
        else:
            test_m = evaluate_model(encoder, decoder, train_g, g, etype_target, test_edges)
        history['test'] = test_m
        print("\n=== [TEST] ===")
        print(" | ".join(f"{key}: {value:.4f}" for key, value in test_m.items()))
    
    print("\n[SUCCESSO] Addestramento completato.")
    history['train_g'], history['test_edges'] = train_g, test_edges

    parameters = {
        "learning_rate":lr, 
        "emb_dimension":h_dim, 
        "dropout":dropout,
        "num_neg":num_neg_per_pos, 
        "train_frac_edge_hide":edge_hide_frac, 
        "val_frac":val_frac, 
        "test_frac":test_frac,
        "eval_every":eval_every, 
        "patience":patience, 
        "weight_decay":weight_decay,
        "seed":seed,
    }
    return encoder, decoder, history, parameters

# %% VALUTAZIONE: MRR / Hits@k filtrati + AUC
"""
g_mp     : grafo usato per il message passing (solo train_g, non contiene val/test)
g_full   : grafo completo, usato solo per filtrare i positivi noti dal ranking
pos_edges: (src, dst) degli archi da valutare
ks       : valori scelti per testare le posizioni in cui compaiono i medicinali corretti
"""
@torch.no_grad()
def evaluate_model(encoder, decoder, g_mp, g_full, etype, pos_edges, negatives=None, ks=(1, 3, 10)):
    encoder.eval()
    decoder.eval()
    src_type, rel, dst_type = etype
    src, dst = pos_edges

    emb = encoder(g_mp)
    drug_emb, dis_emb = emb[src_type], emb[dst_type]

    # score di ogni farmaco per ciascuna malattia di query: [n_query, n_farmaci]
    scores = (dis_emb[dst] * decoder.W) @ drug_emb.T

    # filtered ranking: gli altri farmaci già indicati per quella malattia non competono
    src_all, dst_all = g_full.edges(etype=rel)
    known = torch.zeros(dis_emb.shape[0], drug_emb.shape[0], dtype=torch.bool)  # restituisce tensore riempito con valore scalare 0 in booleano (False) --> righe = dis, colonne = drg
    known[dst_all, src_all] = True                                              # inserisco true in tutte le posizioni 
    mask = known[dst]                                                           # tensore con le dst righe da valutare (stessa dimensionalità di known)
    idx = torch.arange(len(src))                                                # crea tensore 1D contenente i valori da 0 a src-1
    mask[idx, src] = False                                                      # dalla matrice maschera si prendono le prime len(src) righe e si mettono in false tutte le src connessioni da valutare
    target = scores[idx, src].unsqueeze(1)                                      # estrae il singolo score del farmaco reale da predire
    scores = scores.masked_fill(mask, float('-inf'))                            # inserisce nelle posizioni dove mask è True il valore -inf --> nascondo il target
    ranks = (scores > target).sum(dim=1) + 1                                    # controlla lo scalare di ogni farmaco con il target per calcolarne la posizione in classifica

    metrics = {'mrr': (1.0 / ranks.float()).mean().item(),                      # Mean Reciprocal Rank: valutazione statistica, per ogni singola query individua la posizione (il rank) della prima risposta corretta, il valore della metrica è l'inverso della posizione (1/pos)
                'mean_rank': ranks.float().mean().item()}
    
    for k in ks:
        metrics[f'hits@{k}'] = (ranks <= k).float().mean().item()               # hits@k: metrica che misura la proporzione di test dove le entità corrette appaiono nelle top k posizioni delle ranking list

    # AUC con negativi campionati (stessi embedding per positivi e negativi)
    if negatives:                                                               # Ottengo i campioni negativi di nodi src e dst
        neg_src = negatives['src']
        neg_dst = negatives['dst']
    else:
        neg_src, neg_dst = generate_negative_samples(g_full, etype, dst)            
   
    pos_s = decoder(drug_emb[src], dis_emb[dst])                                # calcolo risultato della rete sui valori positivi
    neg_s = decoder(drug_emb[neg_src], dis_emb[neg_dst])                        # calcolo risultato della rete sui valori negativi
    labels = torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)]).numpy()    # inserisce 1 sui nodi veri e 0 su quelli falsi
    probability = torch.cat([pos_s, neg_s]).sigmoid().numpy()                             # sigmoide per avere i valori nel range della probabilità
    metrics['auc'] = roc_auc_score(labels, probability)                                        # calcola auc_score

    return metrics