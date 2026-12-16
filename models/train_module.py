from models.model_manager import build_model
from dataset_and_negatives.datasets_and_negatives_fixed import *
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.RGCN_model import *
from module_for_graph import *
import models.model_manager as mm
from models.decoder import *
"""
sup_frac : edge train fraction used as supervised in each epoch; this edges are removed from message passing of that epoch 
                (in this way the model doesn't see the edge that it has to predict).
               if 1.0 this process is deactivated (all edge are present on the graph).
patience : number of consecutive evaluation without improvement of MRR before stop.
""" 
def train_pipeline(g, mappings, etype_target, model_name, decoder_name, saved=True, split_path="", negatives_path=None, 
                    num_epochs=300, lr=0.01, h_dim=64, h_dim_rel=None, dropout=0.2,
                    gamma=1.0, num_neg_per_pos=1, edge_hide_frac=0.5, val_frac=0.1, test_frac=0.1,
                    eval_every=0.5, patience=10, weight_decay=1e-5, relations_to_train=None, seed=42,
                    max_pos_per_rel=1000, num_heads=1, weight_target=2):
    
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
    
        print(f"Number of target edges -> Train: {train_g.num_edges(etype_target)} | Val: {len(val_edges[0])} | Test: {len(test_edges[0])}")

    print("\n=== [TRAINING] ===")
    # if model_name != 'TransR':
    #     encoder= build_model(model_name, train_g, h_dim, dropout, h_dim_rel, gamma,)
    #     decoder = DistMultDecoder(h_dim)
    # else:
    #     encoder, decoder = build_model(model_name=model_name, train_g=train_g, h_dim=h_dim, h_dim_rel=h_dim_rel, gamma=gamma)
    encoder = mm.build_model(model_name=model_name, train_g=train_g, h_dim=h_dim, dropout=dropout, num_heads=num_heads)
    decoder = mm.build_decoder(decoder_name=decoder_name, train_g=train_g, h_dim=h_dim, h_dim_rel=h_dim_rel, gamma=gamma, etype=etype_target)

    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()                  

    train_src_tensor_edges, train_dst_tensor_edges = train_g.edges(etype=etype_target)
    
    # TODO: TEST DA RIMUOVERE
    # print("########## TEST ##########")
    # print(train_g.num_edges(etype_target))
    # print(len(train_src_tensor_edges))

    n_edges_train = len(train_src_tensor_edges)

    history = {'epochs': [], 'train_loss': [], 'val_auc': [], 'val_mrr': [], 'val_hits@10': []}
    best_mrr, best_state, bad_evals = -1.0, None, 0
    if negatives_path:
        negatives, seed, k = load_negatives(negatives_path, mappings)
    else:
        negatives = None
        seed = seed

    for epoch in range(1, num_epochs+1):
        encoder.train()
        decoder.train()

        # --- graph for message passing + positive for supervision ---
        if edge_hide_frac < 1.0:
            ids_to_hide = torch.randperm(n_edges_train)[:max(1, int(n_edges_train * edge_hide_frac))]
            g_mp = dgl.remove_edges(train_g, ids_to_hide, etype=etype_target)
            g_mp = dgl.remove_edges(g_mp, ids_to_hide, etype=inv)
            # Getting id of target nodes
            src_pos_id, dst_pos_id = train_src_tensor_edges[ids_to_hide], train_dst_tensor_edges[ids_to_hide]
        else:
            g_mp, src_pos_id, dst_pos_id = train_g, train_src_tensor_edges, train_dst_tensor_edges
        
        # Forward --> Computing embedding
        emb = encoder(g_mp)
        
        if not relations_to_train:
            # decoder --> Computing numeric score for negative and positive samples
            pos_scores = decoder(emb[src_type][src_pos_id], emb[dst_type][dst_pos_id])

            # Generate random negatives to train the model
            neg_src, neg_dst = generate_negative_samples(g, etype_target, dst_pos_id, num_neg_per_pos)     

            neg_scores = decoder(emb[src_type][neg_src], emb[dst_type][neg_dst])

            # Backward
            logits = torch.cat([pos_scores, neg_scores])
            labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
            loss = criterion(logits, labels)
        else:
            loss = 0
            # weight_target = 50 # TODO: tested con 2, 5, 20, 50
            # TODO: weighted loss test
            # weights = {et: 1.0 / max(1, g.num_edges(etype=et)) for et in relations_to_train}
            # norm = sum(weights.values())
            # weights = {et: p / norm * len(relations_to_train) for et, p in weights.items()}  # normalizzati attorno a 1
            
            for edge_type in relations_to_train:

                src_type, _, dst_type = edge_type
                src_all, dst_all = train_g.edges(etype=edge_type)

                # Undersamplig for big relations (like ASSOCIATED_WITH: 281k edges)
                if len(src_all) > max_pos_per_rel:
                    node_id = torch.randperm(len(src_all))[:max_pos_per_rel]
                    src_all, dst_all = src_all[node_id], dst_all[node_id]
                
                neg_src, neg_dst = generate_negative_samples(g, edge_type, dst_all, num_neg_per_pos)

                # Forward
                pos_scores = decoder.decoder(edge_type, emb[src_type][src_all], emb[dst_type][dst_all])
                neg_scores = decoder.decoder(edge_type, emb[src_type][neg_src], emb[dst_type][neg_dst])
                # pos_scores = decoder(emb[src_type][src_all], emb[dst_type][dst_all])
                # neg_scores = decoder(emb[src_type][neg_src], emb[dst_type][neg_dst])

                # Backward
                logits = torch.cat([pos_scores, neg_scores])
                labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
                # loss = loss + criterion(logits, labels)
                # TODO: test del peso
                contribution = criterion(logits, labels)
                weight = weight_target if edge_type == etype_target else 1.0
                # weight = weights[edge_type]
                loss = loss + weight * contribution
                

        # Zeroing gradient computed in the last interaction
        optimizer.zero_grad()
        # Computing new gradient
        loss.backward()
        # Take computed gradient and and update both the layer weights and the start embedding according to the learning rate
        optimizer.step()

        # --- Validation: message passing su train_g ---
        if epoch == 1 or epoch % eval_every == 0:
            metrics = evaluate_model(encoder, decoder, train_g, g, etype_target, val_edges, 
                                        negatives['val'] if negatives else None) 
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
        
    # --- Retrieving the best model and final test evaluation ---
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
    
    print("\n[SUCCESS] Training complete.")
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
g_mp     : graph used for message passing (only train_g, it doesn't contains val/test)
g_full   : complete graph, it is uesed only to filter out known positive from ranking
pos_edges: (src, dst) of egde that have to be evaluated
ks       : choosen values to test the rank position where correct drugs appear
"""
@torch.no_grad()
def evaluate_model(encoder, decoder, g_mp, g_full, etype, pos_edges, negatives=None, ks=(1, 3, 10)):
    encoder.eval()
    decoder.eval()
    src_type, rel, dst_type = etype
    src, dst = pos_edges

    emb = encoder(g_mp)
    drug_emb, dis_emb = emb[src_type], emb[dst_type]

    # Scoring every drug for each disease: [n_query, n_drug]
    # scores = (dis_emb[dst] * decoder.W) @ drug_emb.T
    scores = decoder.score_all(dis_emb, drug_emb, dst)
    # filtered ranking: the other drugs already indicated for the disease are not took into account
    src_all, dst_all = g_full.edges(etype=rel)
    known = torch.zeros(dis_emb.shape[0], drug_emb.shape[0], dtype=torch.bool)  # getting the tensor with the boolean scalar value 0 (False) --> row = dis, col = drg
    known[dst_all, src_all] = True                                              # putting true in all the position 
    mask = known[dst]                                                           # tensor with dst row that have to be evaluated (same dimension of known)
    idx = torch.arange(len(src))                                                # create a 1D tensor that contains values from 0 to src-1
    mask[idx, src] = False                                                      # from matrix mask are taken the first len(src) row, and all the src connection target (that have to be evaluated) get the value false
    target = scores[idx, src].unsqueeze(1)                                      # extract the true drug single score that have to be predict
    scores = scores.masked_fill(mask, float('-inf'))                            # hide the target: insert in the score vector, where in matrix mask position are True, the value -inf
    ranks = (scores > target).sum(dim=1) + 1                                    # to evaluate the position score it checks the scalar product drugs with the disease target

    metrics = {'mrr': (1.0 / ranks.float()).mean().item(),                      # Mean Reciprocal Rank: stochastic evaluation, for each query it finds the position (rank) of the first correct answer, the metric value is the inverse of the position (1/pos)
                'mean_rank': ranks.float().mean().item()}
    
    for k in ks:
        metrics[f'hits@{k}'] = (ranks <= k).float().mean().item()               # hits@k: it measure the proportion of the test where the correct entities appears in the first k position of the ranking list.

    # AUC with negatives sampled (same embedding for positives e negatives)
    if negatives:                                                               # getting negative samples of both src and dst nodes
        neg_src = negatives['src']
        neg_dst = negatives['dst']
    else:
        neg_src, neg_dst = generate_negative_samples(g_full, etype, dst)            
   
    pos_s = decoder(drug_emb[src], dis_emb[dst])                                # computing results of the network on positive values
    neg_s = decoder(drug_emb[neg_src], dis_emb[neg_dst])                        # computing results of the network on negative values
    labels = torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)]).numpy()    # label 1 = true nodes, 0 = false node
    probability = torch.cat([pos_s, neg_s]).sigmoid().numpy()                        # sigmoid to convert values into probability range
    metrics['auc'] = roc_auc_score(labels, probability)                              # compute auc_score

    return metrics