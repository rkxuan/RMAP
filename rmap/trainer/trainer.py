import os
import copy
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import List, Tuple, Dict, Optional, Any
from rmap.system import Agent
from rmap.lm import Language_Model
from rmap.utils.focalloss import FocalLoss
from rmap.emb import AgentEncoder, AgentEncoder_, LeafPredictor, LinkPredictor
from rmap.environment.agents.agent_registry import AgentRegistry
from rmap.environment.tools.reader.readers import JSONLReader

class TopologyDataset(Dataset):
    def __init__(self, embgraphs: List[Dict]):
        self.data = embgraphs

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

class Trainer:
    def __init__(
        self,
        datas: List[Dict],
        leafposs: int,
        linkposs: int,
        domain: str,
        agent_names: List[str],
        final_agent_class: str,
        lm_name: str,
        model_name:str,
        save_folder_path: str,
        logger: Any,
        lr: float = 0.001,
        epochs: int = 1000,
        batch_size: int = 4,
        device: str = 'cuda',
        agent_semantic: str = "full",
    ):
        self.domain = domain
        self.leafposs = leafposs
        self.linkposs = linkposs
        self.textgraphs = datas
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.agent_names = agent_names
        self.final_agent_class = final_agent_class
        agent_pool = [AgentRegistry.get(agent, self.domain, None) for agent in agent_names]
        final_agent = AgentRegistry.get(final_agent_class, self.domain, None)
        self.agents_info = [(agent.agent_name, agent.agent_description) for agent in agent_pool]
        self.final_agent_info = (final_agent.agent_name, final_agent.agent_description)
        self.logger = logger

        self.device = device
        self.lm_name = lm_name
        self.lm = Language_Model(lm_name, device=device)
        self.model_name = model_name
        self.hidden_dim = self.lm.hidden_dim
        self.dagent_encoder = AgentEncoder(self.hidden_dim, self.device)
        self.sagent_encoder = AgentEncoder_(self.hidden_dim, self.device)
        self.leaf_predictor = LeafPredictor(self.hidden_dim, self.device)
        self.link_predictor = LinkPredictor(self.hidden_dim, self.device)
        self.agent_semantic = agent_semantic

        self.save_folder_path = os.path.join(save_folder_path)
        if not os.path.exists(self.save_folder_path):
            os.makedirs(self.save_folder_path)

        print(f"Training with {len(self.textgraphs)} graphs.")
  
    def text2emb(self):
        # for each textgraph:
        # query (str): user input
        # nodes (List[Tuple[str, str, str, str]]): (agent_id, agent_class, agent_description, agent_output)
        # edgeindex (List[Tuple[str, str]]): each edge is (src_agent_id, dst_agent_id)

        # for each embgraph:
        # query (str): input embedding
        # edgeindex (List[Tuple[str, str]]): each edge is (src_agent_id, dst_agent_id)
        # agent_layers (List[List[Dict]]): agents in each layer
        # final_node_info (Dict): FinalDecision

        emb_batch_size = 64
        self.embgraphs = []

        all_static_agent_pairs = self.agents_info + [self.final_agent_info]
        static_names = [name for name, desc in all_static_agent_pairs]
        static_descriptions = [desc for name, desc in all_static_agent_pairs]
        static_desc_embeds = self.lm.embedding(texts=static_descriptions)
        print("LM embeds agent descriptions done")
        agent_desc_emb_map = {name: static_desc_embeds[i] for i, name in enumerate(static_names)}
        self.agent_desc_emb_map = agent_desc_emb_map

        all_query_texts: List[str] = []
        all_output_texts: List[str] = []
        query_map: List[int] = []  # index -> graph_idx
        output_map: List[Tuple[int, int]] = []  # index -> (graph_idx, node_idx)

        for graph_idx, text_graph in enumerate(self.textgraphs):
            q_text = text_graph["query"]
            all_query_texts.append(q_text)
            query_map.append(graph_idx)
            nodes = text_graph["nodes"]
            for node_idx, (node_id, node_cls, desc_raw, out_text) in enumerate(nodes):
                all_output_texts.append(out_text)
                output_map.append((graph_idx, node_idx))

        total_query = len(all_query_texts)
        query_emb_storage = {}
        if total_query > 0:
            all_query_emb = torch.empty((total_query, self.lm.hidden_dim), device=self.device)
            for start in range(0, total_query, emb_batch_size):
                end = min(start + emb_batch_size, total_query)
                batch_q = all_query_texts[start:end]
                batch_q_emb = self.lm.embedding(batch_q)
                all_query_emb[start:end] = batch_q_emb
                print(f"LM embeds queries from {start} to {end - 1} in {total_query}")
            for idx, g_idx in enumerate(query_map):
                query_emb_storage[g_idx] = all_query_emb[idx]

        total_output = len(all_output_texts)
        output_emb_storage = {}
        for g_idx in range(len(self.textgraphs)):
            output_emb_storage[g_idx] = []
        if total_output > 0:
            all_out_emb = torch.empty((total_output, self.lm.hidden_dim), device=self.device)
            for start in range(0, total_output, emb_batch_size):
                end = min(start + emb_batch_size, total_output)
                batch_out = all_output_texts[start:end]
                batch_out_emb = self.lm.embedding(batch_out)
                all_out_emb[start:end] = batch_out_emb
                print(f"LM embeds outputs from {start} to {end - 1} in {total_output}")
            for text_idx, (g_idx, n_idx) in enumerate(output_map):
                emb_vec = all_out_emb[text_idx]
                output_emb_storage[g_idx].append(emb_vec)

        self.leafnegs = 0
        self.linknegs = 0
        for g_idx, raw_graph in enumerate(self.textgraphs):
            nodes_raw = raw_graph["nodes"]
            edgeindex = raw_graph["edgeindex"]
            current_query_emb = query_emb_storage[g_idx]
            node_output_embs = output_emb_storage[g_idx]

            emb_nodes = []
            for node_idx, (node_id, node_class, _, _) in enumerate(nodes_raw):
                desc_emb = agent_desc_emb_map[node_class]
                output_emb = node_output_embs[node_idx]
                emb_nodes.append({
                    "node_id": node_id,
                    "node_class": node_class,
                    "desc_emb": desc_emb,
                    "output_emb": output_emb,
                    "topo_inputs": [],
                })

            # Topological sort
            node_id_to_info = {n["node_id"]: n for n in emb_nodes}
            adj = {n["node_id"]: [] for n in emb_nodes}
            in_degree = {n["node_id"]: 0 for n in emb_nodes}
            for (src, dst) in edgeindex:
                adj[src].append(dst)
                in_degree[dst] += 1
            layers_id = []
            queue = [nid for nid, deg in in_degree.items() if deg == 0]
            while queue:
                cur_layer_ids = list(set(queue))
                layers_id.append(cur_layer_ids)
                next_queue = []
                for nid in cur_layer_ids:
                    for neighbor in adj[nid]:
                        in_degree[neighbor] -= 1
                        if in_degree[neighbor] == 0:
                            next_queue.append(neighbor)
                queue = next_queue
            
            parent_lens = [1]
            for ids in layers_id[:-1]:
                parent_lens.append(len(ids))

            for length in parent_lens:
                self.leafnegs += (len(self.agent_names) * length)
            self.leafnegs += parent_lens[-1] # for final decision

            nancestors = len(layers_id[0])
            for i in range(2, len(layers_id)):
                self.linknegs += (nancestors * len(layers_id[i]))
                nancestors += len(layers_id[i-1])
    
            agent_layers = []
            final_node_info = None
            for ids in layers_id:
                layer_nodes = []
                for nid in ids:
                    nd = node_id_to_info[nid]
                    if nd["node_class"] in self.agent_names:
                        layer_nodes.append(nd)
                    if nd["node_class"] == self.final_agent_class:
                        final_node_info = nd
                if layer_nodes:
                    agent_layers.append(layer_nodes)

            emb_graph = {
                "query": current_query_emb,
                "edgeindex": edgeindex,
                "agent_layers": agent_layers,
                "final_node_info": final_node_info,
            }
            self.embgraphs.append(emb_graph)
        self.leafnegs -= self.leafposs
        self.linknegs -= self.linkposs
        return self.embgraphs

    def train(self):
        self.text2emb()
        enc_dec_modules = [
            self.dagent_encoder,
            self.sagent_encoder,
            self.leaf_predictor,
            self.link_predictor
        ]

        for m in enc_dec_modules:
            m.train()
        optimizer = torch.optim.Adam(
            params=[p for m in enc_dec_modules for p in m.parameters() if p.requires_grad],
            lr=self.lr
        )
        #criterion = nn.BCELoss(reduction="sum")
        #criterion = FocalLoss(2.0, self.negs, self.poss)
        leafcriterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([self.leafnegs/self.leafposs]).to(self.device),
            reduction="sum"
        )

        linkcriterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([self.linknegs/self.linkposs]).to(self.device),
            reduction="sum"
        )
        

        dataset = TopologyDataset(self.embgraphs)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, collate_fn=lambda x: x)
        normal_agent_embs = torch.stack([self.agent_desc_emb_map[n] for n in self.agent_names])
        all_agent_embs = torch.stack([self.agent_desc_emb_map[n] for n in self.agent_names+[self.final_agent_class]])
        final_desc_emb = self.agent_desc_emb_map[self.final_agent_class].unsqueeze(0)
        

        best_loss = float('inf')
        patience = 0
        best_sencoder_state = None
        best_dencoder_state = None
        best_leaf_predictor_state = None
        best_link_predictor_state = None

        train_start_time = time.time()
        for epoch in range(self.epochs):
            total_loss = 0.0
            total_leaf_loss = 0.0
            total_link_loss = 0.0
            batch_cnt = 0

            for graph_batch in loader:
                optimizer.zero_grad()
                batch_leaf_loss = torch.tensor(0.0, device=self.device)
                batch_link_loss = torch.tensor(0.0, device=self.device)
                leaves = 0
                links = 0
        
                for graph in graph_batch:
                    graph = copy.deepcopy(graph)
                    query_emb = graph["query"]
                    raw_edges = set(tuple(edge) for edge in graph["edgeindex"])
                    agent_layers = graph["agent_layers"]
                    final_node_info = graph["final_node_info"]

                    if len(agent_layers) >= 1:  # exist agents bewteen query and FinalDecision
                        ancestor_nodes = []
                        parent_nodes = []
                        current_nodes = []
                        ancestor_embs = None
                        parent_embs = None
                        current_embs = None

                        # predict agent in t=1
                        current_nodes = agent_layers[0]
                        src_emb = query_emb.unsqueeze(0)
                        current_classes = [n["node_class"] for n in current_nodes]
                        leaf_logits = self.leaf_predictor(src_emb, normal_agent_embs)
                        leaf_labels = [1 if cand in current_classes else 0 for cand in self.agent_names]
                        #print("leaf_logits:", leaf_logits)
                        #print("leaf_labels:", leaf_labels)
                        leaf_labels_tensor = torch.tensor(leaf_labels, dtype=torch.float32, device=self.device)
                        loss_leaf = leafcriterion(leaf_logits, leaf_labels_tensor)
                        leaves += len(leaf_labels)
                        batch_leaf_loss = batch_leaf_loss + loss_leaf

                        # update agent in t=1
                        current_desc_embs = torch.stack([n["desc_emb"] for n in current_nodes])
                        current_topo_embs = None
                        if self.agent_semantic != "wo_topo":
                            for n in current_nodes:
                                n["topo_inputs"].append(query_emb)
                            current_topo_embs = [torch.mean(torch.stack(n["topo_inputs"]), dim=0) for n in current_nodes]
                            current_topo_embs = torch.stack(current_topo_embs)
                        current_output_embs = None
                        if self.agent_semantic != "wo_running":
                            current_output_embs = [n["output_emb"] for n in current_nodes]
                            current_output_embs = torch.stack(current_output_embs)
                        current_embs = self.dagent_encoder(current_desc_embs, current_topo_embs, current_output_embs)
                        parent_nodes = current_nodes
                        parent_embs = current_embs

                        
                        for t_idx in range(1, len(agent_layers)):
                            # predict agents (t) -> agents (t+1)
                            current_nodes = agent_layers[t_idx]
                            leaf_logits = self.leaf_predictor(parent_embs, normal_agent_embs)
                            current_class2id = {n["node_class"]: n["node_id"] for n in current_nodes}
                            parent_ids = [n["node_id"] for n in parent_nodes]

                            leaf_labels = []
                            for parent_id in parent_ids:
                                for cand in self.agent_names:
                                    if cand in current_class2id:
                                        current_id = current_class2id[cand]
                                        if (parent_id, current_id) in raw_edges:
                                            leaf_labels.append(1)
                                        else:
                                            leaf_labels.append(0)
                                    else:
                                        leaf_labels.append(0)
                            leaf_labels_tensor = torch.tensor(leaf_labels, dtype=torch.float32, device=self.device)
                            loss_leaf = leafcriterion(leaf_logits, leaf_labels_tensor)
                            #print("leaf_logits:", leaf_logits)
                            #print("leaf_labels_tensor:", leaf_labels_tensor)
                            leaves += len(leaf_labels)
                            batch_leaf_loss = batch_leaf_loss + loss_leaf

                            # update
                            current_desc_embs = [n["desc_emb"] for n in current_nodes]
                            current_desc_embs = torch.stack(current_desc_embs)
                            current_topo_embs = None
                            if self.agent_semantic != "wo_topo":
                                for idx, parent in enumerate(parent_nodes):
                                    for current in current_nodes:
                                        if (parent["node_id"], current["node_id"]) in raw_edges:
                                            current["topo_inputs"].append(parent_embs[idx])
                                current_topo_embs = [torch.mean(torch.stack(n["topo_inputs"]), dim=0) if n["topo_inputs"] else torch.zeros_like(n["desc_emb"]) for n in current_nodes]
                                current_topo_embs = torch.stack(current_topo_embs)
            
                            # agents (<t) -> agents (t+1)
                            current_embs = self.sagent_encoder(current_desc_embs, current_topo_embs)
                            if ancestor_nodes:
                                ancestor_ids = [n["node_id"] for n in ancestor_nodes]
                                current_ids = [n["node_id"] for n in current_nodes]
                                link_logits = self.link_predictor(ancestor_embs, current_embs)
                                link_labels = [1 if (aid, cid) in raw_edges else 0 for aid in ancestor_ids for cid in
                                               current_ids]
                                link_labels_tensor = torch.tensor(link_labels, dtype=torch.float32, device=self.device)
                                loss_link = linkcriterion(link_logits, link_labels_tensor)
                                links += len(link_labels)
                                batch_link_loss = batch_link_loss + loss_link

                                if self.agent_semantic != "wo_topo":
                                    for idx, ancestor in enumerate(ancestor_nodes):
                                        for current in current_nodes:
                                            if (ancestor["node_id"], current["node_id"]) in raw_edges:
                                                current["topo_inputs"].append(ancestor_embs[idx])
                                    current_topo_embs = [torch.mean(torch.stack(n["topo_inputs"]), dim=0) if n["topo_inputs"] else torch.zeros_like(n["desc_emb"]) for n in current_nodes]
                                    current_topo_embs = torch.stack(current_topo_embs)
                            
                            current_output_embs = None
                            if self.agent_semantic != "wo_running":
                                current_output_embs = [n["output_emb"] for n in current_nodes]
                                current_output_embs = torch.stack(current_output_embs)
                            current_embs = self.dagent_encoder(current_desc_embs, current_topo_embs, current_output_embs)

                            parent_nodes = current_nodes
                            parent_embs = current_embs
                            ancestor_nodes.extend(parent_nodes)
                            if ancestor_embs is None:
                                ancestor_embs = parent_embs
                            else:
                                ancestor_embs = torch.cat([ancestor_embs, parent_embs])

                        # -> final decition
                        leaf_logits = self.leaf_predictor(parent_embs, all_agent_embs)
                        final_id = final_node_info["node_id"]
                        leaf_labels = [0] * len(parent_nodes) * len(self.agent_names) + [1 if (parent["node_id"], final_id) in raw_edges else 0 for parent in parent_nodes]
                        leaf_labels_tensor = torch.tensor(leaf_labels, dtype=torch.float32, device=self.device)
                        #print("leaf_logits:", leaf_logits)
                        #print("leaf_labels_tensor:", leaf_labels_tensor)
                        loss_leaf = leafcriterion(leaf_logits, leaf_labels_tensor)
                        leaves += len(leaf_labels)
                        batch_leaf_loss = batch_leaf_loss + loss_leaf

                        final_topo_emb = None
                        if self.agent_semantic != "wo_topo":
                            for idx, parent in enumerate(parent_nodes):
                                if (parent["node_id"], final_id) in raw_edges:
                                    final_node_info["topo_inputs"].append(parent_embs[idx])
                            final_topo_emb = torch.mean(torch.stack(final_node_info["topo_inputs"]), dim=0) if final_node_info["topo_inputs"] else torch.zeros_like(final_node_info["desc_emb"])
                            final_topo_emb = final_topo_emb.reshape(1, -1)
                        # 2. last normal agent layer -> FinalDecision
                        final_emb = self.sagent_encoder(final_desc_emb, final_topo_emb)
                        if ancestor_nodes:
                            anc_ids = [n["node_id"] for n in ancestor_nodes]
                            link_logits = self.link_predictor(ancestor_embs, final_emb)
                            link_labels = [1 if (anc_id, final_id) in raw_edges else 0 for anc_id in anc_ids]
                            link_labels_tensor = torch.tensor(link_labels, dtype=torch.float32, device=self.device)
                            loss_link = linkcriterion(link_logits, link_labels_tensor)
                            links += len(link_labels)
                            batch_link_loss = batch_link_loss + loss_link
            

                    else:
                        src_emb = query_emb.unsqueeze(0)                        
                        leaf_logits = self.leaf_predictor(src_emb, all_agent_embs)
                        leaf_labels = [0] * len(self.agent_names) + [1] 
                        leaf_labels_tensor = torch.tensor(leaf_labels, dtype=torch.float32, device=self.device)
                        loss_leaf = leafcriterion(leaf_logits, leaf_labels_tensor)
                        leaves += len(leaf_labels)
                        batch_leaf_loss = batch_leaf_loss + loss_leaf

                batch_avg_leaf = batch_leaf_loss / leaves
                batch_avg_link = batch_link_loss / links if links > 0  else batch_link_loss
                batch_avg_total = batch_avg_leaf + batch_avg_link

                batch_avg_total.backward()
                optimizer.step()

                total_loss += batch_avg_total.item()
                total_leaf_loss += batch_avg_leaf.item()
                total_link_loss += batch_avg_link.item()
                batch_cnt += 1
                print(f"Batch {batch_cnt}/{len(loader)} | Total: {batch_avg_total:.4f} | Leaf: {batch_avg_leaf:.4f} | Link: {batch_avg_link:.4f}")

            epoch_avg_loss = total_loss / batch_cnt
            epoch_info = f"Epoch {epoch} | Total: {epoch_avg_loss:.4f}"
            print(epoch_info)
            self.logger.get_train_batch_record(epoch_info)

            if total_loss < best_loss:
                best_loss = total_loss
                best_sencoder_state = copy.deepcopy(self.sagent_encoder.state_dict())
                best_dencoder_state = copy.deepcopy(self.dagent_encoder.state_dict())
                best_leaf_predictor_state = copy.deepcopy(self.leaf_predictor.state_dict())
                best_link_predictor_state = copy.deepcopy(self.link_predictor.state_dict())
                patience = 0
            else:
                patience += 1
            if patience > 20:
                print(f"Early stop in Epoch {epoch}")
                break

        torch.save(best_sencoder_state, os.path.join(self.save_folder_path, self.model_name + "_" + self.agent_semantic + "_True_sagent_encoder.pth"))
        torch.save(best_dencoder_state, os.path.join(self.save_folder_path, self.model_name + "_" + self.agent_semantic + "_True_dagent_encoder.pth"))
        torch.save(best_leaf_predictor_state, os.path.join(self.save_folder_path, self.model_name + "_" + self.agent_semantic + "_True_leaf_predictor.pth"))
        torch.save(best_link_predictor_state, os.path.join(self.save_folder_path, self.model_name + "_" + self.agent_semantic + "_True_link_predictor.pth"))
        
        train_time = (time.time()-train_start_time) / self.epochs
        self.logger.get_train_time(train_time)
