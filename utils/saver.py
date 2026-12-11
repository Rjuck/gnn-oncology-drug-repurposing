import os
import json, time, csv
from pathlib import Path

def add_model_results(history, model_name, decoder_name, seed, out_dir, file_name="results.csv"):
    test = history.get('test', {})
    row = {'model': model_name, 'decoder': decoder_name,'seed': seed, **test}
    path = str(Path(out_dir) / file_name)
    
    exist = os.path.exists(path)
    
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if not exist:
            w.writeheader()
        w.writerow(row)

def save_results(history, model_name, decoder_name, seed, hyperparams, out_dir, split_path, neg_file):
    Path(out_dir).mkdir(exist_ok=True)

    record = {
        'model': model_name,
        'seed': seed,
        'hyperparams': hyperparams,
        'split_file': split_path,
        'negatives_file': neg_file,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'epochs': history['epochs'],
        'train_loss': history['train_loss'],
        'val_auc': history['val_auc'],
        'val_mrr': history['val_mrr'],
        'val_hits@10': history['val_hits@10'],
        'test': history.get('test', None),
    }
    file_name = str(Path(out_dir) / f"{model_name}_seed{seed}_lr{hyperparams['learning_rate']}_embdimension{hyperparams['emb_dimension']}.json")
    with open(file_name, 'w') as f:
        json.dump(record, f, indent=1)

    add_model_results(history, model_name, decoder_name, seed, out_dir)
    return file_name