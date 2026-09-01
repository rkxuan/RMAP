import os
import copy
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import List, Tuple, Dict, Optional, Any
from rate.system import Agent
from rate.lm import Language_Model
from rate.utils.focalloss import FocalLoss
from rate.emb import AgentEncoder, LeafPredictor, LinkPredictor
from rate.environment.agents.agent_registry import AgentRegistry
from rate.environment.tools.reader.readers import JSONLReader

class TopologyDataset(Dataset):
    def __init__(self, embgraphs: List[Dict]):
        self.graphs = embgraphs

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]

class BatchTask():
    def __init__(
        self,
        embgraphs: List[Dict],
        normal_agent_names: List[str],
        all_agent_names: List[str],
        normal_agent_des_embs: torch.Tensor,
        all_agent_des_embs: torch.Tensor,
    ):
        self.graphs = copy.deepcopy(embgraphs)
        self.t = 1
        self.mt = max([len(graph["layer2ids"]) for graph in self.graphs])
        self.normal_agent_names = normal_agent_names
        self.all_agent_names = all_agent_names
        self.normal_agent_des_embs = normal_agent_des_embs
        self.all_agent_des_embs = all_agent_des_embs
        self.device = normal_agent_des_embs.device
        for graph in self.graphs:
            graph["layer2ids"] = [[] for _ in range(self.mt - len(graph["layer2ids"]))] + graph[
                "layer2ids"]  # similar to left padding
            graph["parent_ids"] = []

    def return_leaf_xy(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[str]], List[List[str]]]:

        src_embs = []
        leaf_labels = []

        if self.t < self.mt:
            dst_embs = self.normal_agent_des_embs
            dst_classes = self.normal_agent_names
        else:
            dst_embs = self.all_agent_des_embs
            dst_classes = self.all_agent_names

        parrent_ids = []
        current_ids = []
        for graph in self.graphs:
            graph_current_ids = graph["layer2ids"].pop(0)
            if not graph_current_ids:
                parrent_ids.append([])
                current_ids.append([])
                continue

            graph_current_classes = [graph["id2node"][current_id]["node_class"] for current_id in graph_current_ids]
            graph_current_class2id = {current_class: current_id for current_id, current_class in
                                      zip(graph_current_ids, graph_current_classes)}

            parrent_ids.append(graph["parent_ids"])
            current_ids.append(graph_current_ids)
            if not graph["parent_ids"]:
                src_embs.append(graph["query"])
                graph_leaf_labels = [1 if cand in graph_current_classes else 0 for cand in dst_classes]
                leaf_labels.extend(graph_leaf_labels)
            else:
                src_embs.extend([graph["id2node"][parent_id]["emb"] for parent_id in graph["parent_ids"]])
                graph_leaf_labels = []
                for parent_id in graph["parent_ids"]:
                    for cand in dst_classes:
                        if cand in graph_current_class2id:
                            current_id = graph_current_class2id[cand]
                            if (parent_id, current_id) in graph["edgeindex"]:
                                graph_leaf_labels.append(1)
                            else:
                                graph_leaf_labels.append(0)
                        else:
                            graph_leaf_labels.append(0)
                leaf_labels.extend(graph_leaf_labels)
        leaf_labels_tensor = torch.tensor(leaf_labels, dtype=torch.float32, device=self.device)
        src_embs = torch.stack(src_embs)
        return src_embs, dst_embs, leaf_labels_tensor, parrent_ids, current_ids

class Trainer_:
    def __init__(
        self,
        datas: List[Dict],
        poss: int,
        domain: str,
        agent_names: List[str],
        final_agent_class: str,
        lm_name: str,
        model_name: str,
        save_folder_path: str,
        logger: Any,
        lr: float = 0.001,
        epochs: int = 1000,
        batch_size: int = 4,
        device: str = 'cuda',
        agent_semantic: str = "full",
    ):
        self.domain = domain
        self.poss = poss
        self.textgraphs = datas
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.normal_agent_names = agent_names
        self.final_agent_class = final_agent_class
        self.all_agent_names = agent_names + [final_agent_class]
        normal_agent_pool = [AgentRegistry.get(agent, self.domain, None) for agent in agent_names]
        final_agent = AgentRegistry.get(final_agent_class, self.domain, None)
        self.normal_agent_des = [agent.agent_description for agent in normal_agent_pool]
        self.final_agent_des = final_agent.agent_description
        self.all_agent_des = [agent.agent_description for agent in normal_agent_pool] + [final_agent.agent_description]
        self.logger = logger

        self.device = device
        self.lm_name = lm_name
        self.lm = Language_Model(lm_name, device=device)
        self.model_name = model_name
        self.hidden_dim = self.lm.hidden_dim
        self.agent_encoder = AgentEncoder(self.hidden_dim, self.device)
        self.leaf_predictor = LeafPredictor(self.hidden_dim, self.device)
        self.agent_semantic = agent_semantic

        self.save_folder_path = save_folder_path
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
        # layer2ids (List[List[str]]): agent_ids in each layer
        # id2node (Dict): mapping agent_id to agent

        emb_batch_size = 64
        self.embgraphs = []
        static_desc_embeds = self.lm.embedding(texts=self.all_agent_des)
        print("LM embeds agent descriptions done")
        self.normal_agent_des_embs = torch.stack([static_desc_embeds[i] for i, _ in enumerate(self.normal_agent_names)])
        self.normal_agent_2_des_embs = {name: static_desc_embeds[i] for i, name in enumerate(self.normal_agent_names)}
        self.all_agent_des_embs = torch.stack([static_desc_embeds[i] for i, _ in enumerate(self.all_agent_names)])
        self.all_agent_2_des_embs = {name: static_desc_embeds[i] for i, name in enumerate(self.all_agent_names)}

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

        self.negs = 0

        for g_idx, raw_graph in enumerate(self.textgraphs):
            nodes_raw = raw_graph["nodes"]
            edgeindex = set(tuple(edge) for edge in raw_graph["edgeindex"])
            current_query_emb = query_emb_storage[g_idx]
            node_output_embs = output_emb_storage[g_idx]

            emb_nodes = []
            for node_idx, (node_id, node_class, _, _) in enumerate(nodes_raw):
                desc_emb = self.all_agent_2_des_embs[node_class]
                output_emb = node_output_embs[node_idx]
                emb_nodes.append({
                    "node_id": node_id,
                    "node_class": node_class,
                    "desc_emb": desc_emb,
                    "output_emb": output_emb,
                    "topo_inputs": [],
                    "emb": None,
                })

            # Topological sort
            node_id_to_info = {n["node_id"]: n for n in emb_nodes}
            adj = {n["node_id"]: [] for n in emb_nodes}
            in_degree = {n["node_id"]: 0 for n in emb_nodes}
            for (src, dst) in edgeindex:
                adj[src].append(dst)
                in_degree[dst] += 1
            layer2ids = []
            queue = [nid for nid, deg in in_degree.items() if deg == 0]
            while queue:
                cur_layer_ids = list(set(queue))
                layer2ids.append(cur_layer_ids)
                next_queue = []
                for nid in cur_layer_ids:
                    for neighbor in adj[nid]:
                        in_degree[neighbor] -= 1
                        if in_degree[neighbor] == 0:
                            next_queue.append(neighbor)
                queue = next_queue

            parent_lens = [1]
            for ids in layer2ids[:-1]:
                parent_lens.append(len(ids))

            for length in parent_lens:
                self.negs += (len(self.normal_agent_names) * length)
            self.negs += parent_lens[-1] # for final decision
  
            emb_graph = {
                "query": current_query_emb,
                "edgeindex": edgeindex,
                "layer2ids": layer2ids,
                "id2node": node_id_to_info,
            }
            self.embgraphs.append(emb_graph)

        self.negs -= self.poss
        return self.embgraphs

    def train(self):
        self.text2emb()
        enc_dec_modules = [
            self.agent_encoder,
            self.leaf_predictor,
        ]

        for m in enc_dec_modules:
            m.train()
        optimizer = torch.optim.Adam(
            params=[p for m in enc_dec_modules for p in m.parameters() if p.requires_grad],
            lr=self.lr
        )
        
        #criterion = nn.BCELoss(reduction="sum")
        #criterion = FocalLoss(2.0, self.negs, self.poss)
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([self.negs/self.poss]).to(self.device),
            reduction="sum"
        )

        dataset = TopologyDataset(self.embgraphs)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, collate_fn=lambda x: x)
        train_start_time = time.time()

        best_loss = float('inf')
        patience = 0
        best_encoder_state = None
        best_predictor_state = None

        epoch = 0
        for epoch in range(self.epochs):
            total_loss = 0.0
            batch_cnt = 0

            for graph_batch in loader:
                optimizer.zero_grad()
                batch_total_loss = torch.tensor(0.0, device=self.device)
                leafs = 0
                batchtask = BatchTask(
                    graph_batch,
                    self.normal_agent_names,
                    self.all_agent_names,
                    self.normal_agent_des_embs,
                    self.all_agent_des_embs
                )

                graphs = batchtask.graphs
                while batchtask.t <= batchtask.mt:
                    # agent (t) -> agents (t+1)
                    src_embs, dst_embs, leaf_labels_tensor, parrent_ids, current_ids = batchtask.return_leaf_xy()
                    leaf_logits = self.leaf_predictor(src_embs, dst_embs)
                    loss_leaf = criterion(leaf_logits, leaf_labels_tensor)
                    batch_total_loss = batch_total_loss + loss_leaf
                    leafs = leafs + leaf_labels_tensor.shape[0]

                    # update topology semantics
                    current_desc_embs = []
                    current_topo_embs = []
                    current_nodes = []
                    for graph, graph_parent_ids, graph_current_ids in zip(graphs, parrent_ids, current_ids):
                        edgeindex = graph["edgeindex"]
                        graph_current_nodes = [graph["id2node"][graph_current_id] for graph_current_id in graph_current_ids]
                        if not graph_current_nodes:
                            continue
                        graph_parent_nodes = [graph["id2node"][graph_parent_id] for graph_parent_id in graph_parent_ids]
                        current_nodes.extend(graph_current_nodes)
                        current_desc_embs.extend([n["desc_emb"] for n in graph_current_nodes])
                        if self.agent_semantic != "wo_topo":
                            if graph_parent_nodes:
                                for parent_id, parent in zip(graph_parent_ids, graph_parent_nodes):
                                    for current_id, current in zip(graph_current_ids, graph_current_nodes):
                                        if (parent_id, current_id) in edgeindex:
                                            current["topo_inputs"].append(parent["emb"])
                            else:
                                for current in graph_current_nodes:
                                    current["topo_inputs"].append(graph["query"])
                            current_topo_embs.extend([torch.mean(torch.stack(n["topo_inputs"]), dim=0) if n["topo_inputs"] else torch.zeros_like(n["desc_emb"]) for n in graph_current_nodes])
                    current_desc_embs = torch.stack(current_desc_embs)
                    current_topo_embs = torch.stack(current_topo_embs) if current_topo_embs else None

                    # update output semantics
                    current_output_embs = []
                    if self.agent_semantic != "wo_running":
                        current_output_embs = [n["output_emb"] for n in current_nodes]

                    current_output_embs = torch.stack(current_output_embs) if current_output_embs else None
                    current_embs = self.agent_encoder(current_desc_embs, current_topo_embs, current_output_embs)
                    for i, current in enumerate(current_nodes):
                        current["emb"] = current_embs[i, :]

                    for graph, graph_current_ids in zip(graphs, current_ids):
                        graph["parent_ids"] = graph_current_ids
                    batchtask.t += 1
                batch_avg_loss = batch_total_loss / leafs
                batch_avg_loss.backward()
                optimizer.step()

                batch_cnt += 1
                total_loss += batch_avg_loss.item()
                batch_info = f"Batch {batch_cnt}/{len(loader)} | Leaf: {batch_avg_loss:.4f}"
                print(f"Batch {batch_cnt}/{len(loader)} | Leaf: {batch_avg_loss:.4f}")
                self.logger.get_train_batch_record(batch_info)

            epoch_avg_loss = total_loss / batch_cnt
            epoch_info = f"Epoch {epoch} | Leaf: {epoch_avg_loss:.4f}"
            print(epoch_info)
            self.logger.get_train_batch_record(epoch_info)

            print(f"Epoch {epoch} | Leaf: {epoch_avg_loss:.4f}")
            if total_loss < best_loss:
                best_loss = total_loss
                best_encoder_state = copy.deepcopy(self.agent_encoder.state_dict())
                best_predictor_state = copy.deepcopy(self.leaf_predictor.state_dict())
                patience = 0
            else:
                patience += 1
            if patience > 20:
                print(f"Early stop in Epoch {epoch}")
                break

        torch.save(best_encoder_state, os.path.join(self.save_folder_path, self.model_name + "_" + self.agent_semantic + "_False_agent_encoder.pth"))
        torch.save(best_predictor_state, os.path.join(self.save_folder_path, self.model_name + "_" + self.agent_semantic + "_False_leaf_predictor.pth"))
        train_time = (time.time() - train_start_time) / (epoch+1)
        self.logger.get_train_time(train_time)