#%%
from module_for_graph import generate_negative_samples
from module_for_graph import *
from models.RGCN_model import *
import torch, json

#%% Split Train Test Val
def train_test_val_split(g, mappings, val_frac=0.1, test_frac=0.1, save=False, path=None, etype='INDICATION'):
    inv_mapping = {k: {v: key for key, v in sub_dict.items()} for k, sub_dict in mappings.items()}

    src, dst = g.edges(etype=etype)  # src: DRG, dst: DIS
    src_indices = src.tolist()
    src_ids = [inv_mapping['DRG'][idx] for idx in src_indices]

    dst_indices = dst.tolist()
    dst_ids = [inv_mapping['DIS'][idx] for idx in dst_indices]

    n_edges = len(src_ids)

    torch.manual_seed(42)
    perm = torch.randperm(n_edges)

    n_val = int(n_edges * val_frac)
    n_test = int(n_edges * test_frac)

    val_pos = perm[:n_val]
    test_pos = perm[n_val : n_val + n_test]
    train_pos = perm[n_val + n_test:]

    def coppie(pos):
        return [(src_ids[i], dst_ids[i]) for i in pos.tolist()]

    split = {
        'train': coppie(train_pos),
        'val': coppie(val_pos),
        'test': coppie(test_pos)
    }
    print(f"train {len(split['train'])} | val {len(split['val'])} | test {len(split['test'])}")
    
    if save:
        save_split(split, path)

    return split

#%% Save split
def save_split(split, path):
    json.dump(split, open(path, 'w'), indent=1)
    print(f"train {len(split['train'])} | val {len(split['val'])} | test {len(split['test'])}")

#%% Load dataset
def load_file(path):
    with open(path, "r") as file:
        data = json.load(file)
    return data

#%% From KG ids to DGL ids
def to_dgl_ids(data, mappings):
    drg2idx, dis2idx = mappings['DRG'], mappings['DIS']
    res = {}
    for key, coppie in data.items():
        res[key] = {
            'src': torch.tensor([drg2idx[s] for s, d in coppie]),
            'dst': torch.tensor([dis2idx[d] for s, d in coppie])
        }
    return res

# %% Create Train_g from loaded split
def create_train_subgraph(g, split_map, etype):
    src_type, rel, dst_type = etype
    etype_inverse = (dst_type, f"{rel}_inverse", src_type)

    src_all, dst_all = g.edges(etype=rel)
    n_dst = g.num_nodes(dst_type)
    code_all = src_all * n_dst + dst_all
    idx_map = {c.item(): i for i, c in enumerate(code_all)}    

    def find_edge_id(node_ids):
        edge_ids = node_ids['src'] * n_dst + node_ids['dst']
        return torch.tensor([idx_map[c.item()] for c in edge_ids])

    held = torch.cat([find_edge_id(split_map['val']), find_edge_id(split_map['test'])])

    train_g = dgl.remove_edges(g, held, etype=etype)
    train_g = dgl.remove_edges(train_g, held, etype=etype_inverse)

    return train_g

"""
    g          : COMPLETE graph (used to know all the known positives)
    etype      : ('DRG', 'INDICATION', 'DIS')
    split_dgl  : already converted dict on id DGL (from to_dgl_ids), with 'val' and 'test'
    inv_mapping: dict id DGL -> extern id, per type of node (the one already used)
    path       : where to save JSON file
"""
def create_and_save_negatives(g, mappings, etype, split_dgl, path, num_neg_per_pos=1, seed=42):
    src_type, _, dst_type = etype
    inv_mapping = {k: {v: key for key, v in sub_dict.items()} for k, sub_dict in mappings.items()}

    torch.manual_seed(seed)

    out = {}
    """
        Negatives are fixed only for validation and testing because during trainings negatives are changed every epoch 
        in order to help prevent model to learn that specific type of drugs as negatives instead of a general rule.

        Training --> help the model to learn a general rules to distingue positives from negatives
        Val/Test --> measure the metrics to compare the model
    """
    for key in ('val', 'test'):
        dst_anchor = split_dgl[key]['dst']
        neg_src, neg_dst = generate_negative_samples(g, etype, dst_anchor, num_neg_per_pos)

        out[key] = [
            (inv_mapping[src_type][s.item()], inv_mapping[dst_type][d.item()]) for s, d in zip(neg_src, neg_dst)
        ]
    
    json.dump({'seed':seed, 'num_neg_per_pos':num_neg_per_pos, 'negative':out}, open(path, 'w'), indent=1)
    print(f"Saved Negatives: val {len(out['val'])} | test {len(out['test'])} (seed = {seed})")

    return out

def load_negatives(path, mappings):
    data = load_file(path)

    out = to_dgl_ids(data['negative'], mappings)

    return out, data['seed'], data['num_neg_per_pos']
    

# nodes, edges = create_polars_direct_graph()
# sub_nodes, sub_edges = extract_target_subgraph(nodes, edges, "breast_carcinoma", "breast")

# g, mappings = build_dgl_subgraph(sub_nodes, sub_edges)
# inv_mapping = {k: {v: key for key, v in sub_dict.items()} for k, sub_dict in mappings.items()}

# src, dst = g.edges(etype='INDICATION')  # src sicuramente DRG e dst sicuramente DIS
# src_indices = src.tolist()
# src_ids = [inv_mapping['DRG'][idx] for idx in src_indices]

# dst_indices = dst.tolist()
# dst_ids = [inv_mapping['DIS'][idx] for idx in dst_indices]


# n_edges = len(src_ids)
# val_frac = 0.1
# test_frac = 0.1

# torch.manual_seed(42)
# perm = torch.randperm(n_edges)

# n_val = int(n_edges * val_frac)
# n_test = int(n_edges * test_frac)

# val_pos = perm[:n_val]
# test_pos = perm[n_val : n_val + n_test]
# train_pos = perm[n_val + n_test:]

# def coppie(pos):
#     return [(src_ids[i], dst_ids[i]) for i in pos.tolist()]

# split = {
#     'train': coppie(train_pos),
#     'val': coppie(val_pos),
#     'test': coppie(test_pos)
# }

# json.dump(split, open('./train_test_val_set/train_val_test_1.json', 'w'), indent=1)
# print(f"train {len(split['train'])} | val {len(split['val'])} | test {len(split['test'])}")