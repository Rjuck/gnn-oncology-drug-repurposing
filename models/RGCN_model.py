# %%
import dgl.nn as dglnn
import torch
import torch.nn as nn
import torch.nn.functional as F

class RGCNModel(nn.Module):
    # Costruttore e Layer
    '''
    h_dim: dimensione nascosta, indica la lunghezza del vettore di numeri che si usa per descrivere ogni singolo nodo (embedding)
    '''
    def __init__(self, g, h_dim, dropout=0.2):
        super().__init__()
        # Inizializzazione dei dizionari di embedding per ogni tipo di nodo
        # perché OptimusKG non fornisce features numeriche intrinseche.
        self.node_embeds = nn.ModuleDict({
            # nn.Embedding serve per convertire i valori non numerici di OptimusKG in valori numerici
            # ogni riga corrisponde a un nodo del grafo
            ntype: nn.Embedding(g.num_nodes(ntype), h_dim) for ntype in g.ntypes
        })
        # Inizializza la matrice dei pesi degli embedding per ciascun tipo di nodo tramite Xavier Uniform
        # poi con l'allenamento vengono modificati per far sì che nodi biologicamente simili abbiano vettori numerici simili 
        for emb in self.node_embeds.values():
            nn.init.xavier_uniform_(emb.weight)

        # Layer convoluzionali Relazionali (2 layer per sfruttare il 2-hop)
        # dglnn.HeterographConv dice al modello di creare una convoluzione diversa per ogni tipo di arco etype presente
        def make_conv():
            return dglnn.HeteroGraphConv({
                etype: dglnn.GraphConv(h_dim, h_dim, norm='both', weight=True, bias=False, allow_zero_in_degree=True)
                for etype in g.canonical_etypes}, 
                aggregate='sum')                                                                            # sum dice al modello di sommare tutti i messaggi che riceve da ogni tipo di nodo
        
        # Creazione dei 2 layer per i 2-hop
        self.conv1, self.conv2 = make_conv(), make_conv()

        # self-loop: W0 * h_i --> permette il calcolo di 1hop partendo dal valore precedente del nodo (fa da backup)
        self.self_loop1 = nn.ModuleDict({ntype: nn.Linear(h_dim, h_dim, bias=False) for ntype in g.ntypes}) # Permette al nodo di conservare parte della propria identità
        self.self_loop2 = nn.ModuleDict({ntype: nn.Linear(h_dim, h_dim, bias=False) for ntype in g.ntypes})
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _layer(conv, self_lin, g, h):
        out = conv(g, h)            # HeteroGraphConv restituisce solo i tipi di nodo che ricevono archi ---> nodi senza archi entranti ricevono solo il self-loop
        new = {}                                                                                    
        for ntype, x in h.items():                                                                  
            z = self_lin[ntype](x)  # self_lin mantiene il valore del nodo allo strato precedente   
            if ntype in out:         
                z = z + out[ntype]  # somma il valore del nodo con quello dei vicini
            new[ntype] = z
        return new
        
    # Dichiarazione come far fluire i dati tra i layer
    def forward(self, g):
        # 1 -> si recuperano gli embedding iniziali (Layer 0)
        h = {ntype: embeded.weight for ntype, embeded in self.node_embeds.items()}  # h = embedding iniziali

        # 2 -> primo salto di convoluzione (1-hop message passing) + attivazione
        # message passing: ogni nodo invia il proprio vettore numerico ai nodi vicini di 1 grado seguendo le regole e i pesi specifici di ogni arco
        h = self._layer(self.conv1, self.self_loop1, g, h)                          # h = h1
        # Funzione di attivazione ReLU (azzera i valori negativi) per introdurre la non linearità, così permette al modello di imparare relazioni biologiche complesse e non semplicemente lineari
        h = {ntype: self.dropout(F.relu(emb)) for ntype, emb in h.items()}          # h viene aggiustata con relu e dropout

        # 3 -> secondo salto di convoluzione (2-hop message passing)
        # Permette di fare viaggiare le informazioni al secondo layer di nodi vicini(vicini di vicini), così aggiornato tutti i propri embeddings
        h = self._layer(self.conv2, self.self_loop2, g, h)                          # restituisce h = h2 (usato h1 per calcolarlo)

        # Restituisce un dizionario contenente i vettori densi finali per ogni nodo
        return h

# Funzione che calcola la probabilità che esista un legame tra due nodi
# DistMult = Distance multiplicative --> algoritmo standard e più semplice per la link prediction nei KG
class DistMultDecoder(nn.Module):
    def __init__(self, h_dim):
        super().__init__()
        # Ogni relazione ha una coordinata diagonale nello spazio latente
        self.W = nn.Parameter(torch.randn(h_dim))                                   # memorizziamo solo il vettore con i valori della diagonale, perché tanto gli altri valori sono 0

    def forward(self, src_emb, dst_emb):
        # Calcola lo score lineare bilineare: src * W * dst
        return torch.sum(src_emb * self.W * dst_emb, dim=-1)