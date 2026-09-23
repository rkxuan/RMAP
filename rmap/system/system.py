import os
import time
import copy
import torch
import asyncio
import shortuuid
from typing import Tuple, Any, List, Optional, Dict
from collections import defaultdict

from rmap.lm import Language_Model
from rmap.emb import AgentEncoder, AgentEncoder_, LeafPredictor, LinkPredictor
from rmap.utils.const import SELF_ROOT
from rmap.utils.unionfind import UnionFind
from rmap.utils.globals import Nedges, Nagents
from rmap.utils.globals import Execution_Time, Encoding_Time
from rmap.utils.globals import Ageneration_Time, Lgeneration_Time
from rmap.utils.globals import Encoding_Memory, Ageneration_Memory, Lgeneration_Memory
from rmap.system.agent import Agent
from rmap.system.message import Message
from rmap.system.operation import Operation
from rmap.system.visualize import visualize_topology
from rmap.environment.agents.agent_registry import AgentRegistry
from rmap.environment.operations.operation_registry import OperationRegistry

class System():
    """
    The system is composed of multi agents.
    And these agents will communicate with each other on tasks given by the user
    The communication protocol is isomorphic to the topological distribution
    Finally, one system decision agent will map {answer of agent} -> system_answer

    Attributes:
        domain (str): Unique identifier for the place which the agent is used for.
        agent_names (List[str]): The names of agents in the system.
        model_name (str): The name of large language model used for operations and agents in the system.
        lm (Language_Model): The language model used for text embedding.
        tasks (List[str]): The unique identifiers for tasks in the system.
        task2agents (Dict(str, Dict[str, Agent])): Mapping task_id -> agent_mapping, where agent.id -> agent.
        task2edgelist (Dict[str, List[Tuple[str, str]]]): Mapping task_id -> edgelist, where each edge is (agent_id, agent_id).
        task2decision (Dict(str, Agent)): Mapping task_id -> final decision agent.
        agent_semantic (str): how to describe the information of an agent.
        predict_cross_layer (bool): Whether to predict edges between layer <t and layer t+1 or not.
        device (str): The device the tensor is put on.
        max_length (int): The maximum number of steps for the system to answer a query.

        agent_encoder (torch.Tensor): The encoder of an agent.
        leaf_predictor (torch.Tensor): The predictor for leaf nodes in the topology.
        link_predictor (torch.Tensor): The predictor for edges in the topology.

        self.task2ancestors (Dict[str, List[str]]): Mapping task_id -> ids of agents in layer (time) <t.
        self.task2parents (Dict[str, List[str]]): Mapping task_id -> ids of agents in layer (time) t.
        self.task2leaves (Dict[str, List[str]]): Mapping task_id -> ids of agents in layer (time) t+1.

    Methods:
        flush():
            release information of previous tasks
        num_agents(str):
            return the number of agents
        num_edges(str):
            return the number of edges
        initialize_enc_dec():
            initialize the encoder and decoders for system generation
        add_agent(str, Agent):
            Add a new agent to the system
        add_edge(str, Agent, Agent):
            Add a new edge to the system
        display_topology(str, str, str, bool, bool):
            Displays a textual representation of the sytem topology, with an option for a visual representation
        
        final_decision_prediction(str, Optional[Message]):
            Predict connections to final decision.
        leaf_prediction(str, Optional[Message]):
            Predict connections between layer t and layer t+1.
        link_prediction(str, Optional[Message]):
            Predict connections between layer <t and layer t+1.
        layer_execution(str, Message):
            Execute agents in layer t+1
        random_final_decision_prediction(List[torch.Tensor], List[torch.Tensor], str, Optional[Message]):
            Predict connections to final decision with random sampling, return log_probs.
        random_leaf_prediction(List[torch.nn.Tensor], str, Optional[Message]):
            Predict connections between layer t and layer t+1 with random sampling, return log_probs.
        random_link_prediction(List[torch.nn.Tensor], str, Optional[Message]):
            Predict connections between layer <t and layer t+1 with random sampling, return log_probs.  
        simulated_final_decision_prediction(List[torch.Tensor], List[torch.Tensor], str, Optional[Message]):
            Predict connections to final decision following given trajectory, return new_log_probs
        simulated_leaf_prediction(List[torch.Tensor], List[torch.Tensor], List[str], str, Optional[Message]):
            Predict connections between layer t and layer t+1 following given trajectory, return new_log_probs
        simulated_link_prediction(List[torch.Tensor], List[torch.Tensor],str):
            Predict connections between layer <t and layer t+1 following given trajectory, return new_log_probs
        simulated_layer_execution(str):
            Simulate layer execution, but without execution

        random_darun(Message):
            Generate a system dynamically to answer a query with random sampling, return [log_probs, answer, nagent, nedge].
        simulated_darun(Message, task_id, List[torch.Tensor]):
            Simulate the execution of a dynamic system with fixed trajectory, return new_log_probs
        darun(Message):
            Generate a system dynamically to answer a query.
        sarun(Message, Agents, Dict[str, Agent], List[Tuple[str, str]], Agent):
            Execute a given system to answer a query.
    """

    def __init__(
        self,
        domain: str,
        agent_names: List[str],
        model_name: Optional[str] = None,  # None is mapped to "gpt-4-1106-preview".
        final_agent_class: str = "SystemDecision",
        agent_semantic: str = "full",
        predict_cross_layer: bool = True,
        max_length: int = 5,  # to be > 1
        max_agent_per_layer: int = 2, # If == 0, max_agent_per_layer is not used.
        max_cross_edge_per_agent: int = 1, # If == 0, max_cross_edge_per_agent is not used.

        device: str = 'cuda',
        lm: Optional[torch.nn.Module] = None,
        link_predictor: Optional[torch.nn.Module] = None,
        leaf_predictor: Optional[torch.nn.Module] = None,
        sagent_encoder: Optional[torch.nn.Module] = None,
        dagent_encoder: Optional[torch.nn.Module] = None,
    ):
        self.tasks = []
        self.task2agents = defaultdict(dict)
        self.task2edgelist = defaultdict(list)
        self.task2decision = defaultdict()
        self.task2ancestors = defaultdict(list)
        self.task2parents = defaultdict(list)
        self.task2leaves = defaultdict(list)
        self.domain = domain
        self.agent_names = agent_names
        self.model_name = model_name
        self.final_agent_class = final_agent_class
        self.agent_semantic = agent_semantic
        self.predict_cross_layer = predict_cross_layer
        self.max_length = max_length
        self.max_agent_per_layer = max_agent_per_layer
        self.max_cross_edge_per_agent = max_cross_edge_per_agent

        self.device = device
        self.lm = lm
        self.link_predictor = link_predictor
        self.leaf_predictor = leaf_predictor
        self.sagent_encoder = sagent_encoder
        self.dagent_encoder = dagent_encoder
        # self.initialize_enc_dec()

    def flush(self):
        self.tasks = []
        self.task2agents = defaultdict(dict)
        self.task2edgelist = defaultdict(list)
        self.task2decision = defaultdict()
        self.task2ancestors = defaultdict(list)
        self.task2parents = defaultdict(list)
        self.task2leaves = defaultdict(list)
        self.task2layers = defaultdict(list)

    def num_agents(
        self,
        task_id: str
    ):
        return len(self.task2agents[task_id])

    def num_edges(
        self,
        task_id: str
    ):
        return len(self.task2edgelist[task_id])

    def initialize_enc_dec(self):
        hidden_dim = self.lm.hidden_dim
        self.sagent_encoder = AgentEncoder_(hidden_dim, self.device)
        self.dagent_encoder = AgentEncoder(hidden_dim, self.device)
        self.leaf_predictor = LeafPredictor(hidden_dim, self.device)
        self.link_predictor = LinkPredictor(hidden_dim, self.device)

    def add_agent(
        self,
        task_id: str,
        agent: Agent
    ) -> str:
        agents = self.task2agents[task_id]
        agent_id = shortuuid.ShortUUID().random(length=4)
        while agent_id in agents:
            agent_id = shortuuid.ShortUUID().random(length=5)
        agent.id = agent_id
        agents[agent_id] = agent
        for operation in agent.operations.values():
            operation.agent_id = agent_id
        return agent_id

    def add_edge(
        self,
        task_id: str,
        src_agent: Agent,
        des_agent: Agent,
    ):
        edgelist = self.task2edgelist[task_id]
        src_agent.successors.append(des_agent)
        des_agent.predecessors.append(src_agent)
        edgelist.append((src_agent.id, des_agent.id))

    def display_topology(
        self,
        task_id: str,
        experiment_name: str,
        record_time: str,
        mask_decision=False,
        draw=True
    ):
        if draw:
            visualize_topology(self, task_id=task_id, experiment_name=experiment_name,
                               record_time=record_time, mask_decision=mask_decision, style='pyvis')
        else:
            edgelist = self.task2edgelist[task_id]
            agents = self.task2agents[task_id]
            sorted_edgelist = sorted(edgelist, key=lambda x: (x.src, x.dst))
            for edge in sorted_edgelist:
                src, dst = edge.src, edge.dst
                print("{} ({}) to {} ({})".format(agents[src], src, agents[dst], dst))

    def final_decision_prediction(
        self,
        task_id: str,
        raw_inputs: Optional[Message] = None,
    ):
        #torch.cuda.reset_peak_memory_stats(self.device)
        agents = self.task2agents[task_id]
        parent_ids = self.task2parents[task_id]
        leave_ids = self.task2leaves[task_id]

        final_decision = AgentRegistry.get(self.final_agent_class, self.domain, self.model_name)
        self.add_agent(task_id, final_decision)
        #estart_time = time.time()
        desc_emb = self.lm.embedding(final_decision.agent_description).reshape(-1)
        final_decision.desc_emb = desc_emb
        #Encoding_Time.instance().value.append((estart_time, time.time()))
        if raw_inputs is not None:
            query_emb = self.lm.embedding(raw_inputs.task).reshape(-1)
            final_decision.topo_inputs.append(query_emb)
            #start_time = time.time()

        else:
            #start_time = time.time()
            parent_embs = []
            for parent_id in parent_ids:
                parent = agents[parent_id]
                parent_embs.append(parent.emb)
            parent_embs = torch.stack(parent_embs)

            leaf_desc_embs = [final_decision.desc_emb]
            leaf_desc_embs = torch.stack(leaf_desc_embs, dim=0)

            logits = self.leaf_predictor(parent_embs, leaf_desc_embs)
            edgeindex = torch.where(logits > 0.5)[0].cpu().tolist()
            if not edgeindex:  # there is no connections
                # select a connection with maximal possibility
                edgeindex = [torch.argmax(logits).item()]

            for index in edgeindex:
                src_id = parent_ids[index]
                src_node = agents[src_id]
                self.add_edge(task_id, src_node, final_decision)
                final_decision.topo_inputs.append(src_node.emb)

        #Ageneration_Time.instance().value.append((start_time, time.time()))

        # if self.agent_semantic != "wo_topo":
        #    final_decision.topo_emb = torch.mean(torch.stack(final_decision.topo_inputs), dim=0)
        # final_decision.emb = self.sagent_encoder(final_decision.desc_emb, final_decision.topo_emb)

        leave_ids.append(final_decision.id)
        self.task2decision[task_id] = final_decision
        #Ageneration_Memory.instance().value.append(torch.cuda.max_memory_allocated(self.device)/1024**2)

    def leaf_prediction(
        self,
        task_id: str,
        raw_inputs: Optional[Message] = None,
    ):
        #torch.cuda.reset_peak_memory_stats(self.device)
        agents = self.task2agents[task_id]
        parent_ids = self.task2parents[task_id]
        leave_ids = self.task2leaves[task_id]
        potential_leaves = []
        for agent_name in self.agent_names:
            if agent_name in AgentRegistry.registry:
                agent = AgentRegistry.get(agent_name, self.domain, self.model_name)
                potential_leaves.append(agent)
            else:
                raise Exception(f"Cannot find {agent_name} in the list of registered agents "
                                f"({list(AgentRegistry.keys())})")
        if raw_inputs is not None:
            #estart_time = time.time()
            parent_emb = self.lm.embedding(raw_inputs.task)
            query_emb = parent_emb.reshape(-1)
            leaf_desc_embs = []
            for leaf in potential_leaves:
                desc_emb = self.lm.embedding(leaf.agent_description).reshape(-1)
                leaf.desc_emb = desc_emb
                leaf_desc_embs.append(desc_emb)
            leaf_desc_embs = torch.stack(leaf_desc_embs, dim=0)
            #Encoding_Time.instance().value.append((estart_time, time.time()))

            #start_time = time.time()
            logits = self.leaf_predictor(parent_emb, leaf_desc_embs)
            k = min(self.max_agent_per_layer, logits.shape[0]) if self.max_agent_per_layer > 0 else logits.shape[0]
            topk_probs, topk_idxs = torch.topk(logits, k)
            for prob, index in zip(topk_probs.tolist(), topk_idxs.tolist()):
                if prob <= 0.5:  
                    break
                new_node = potential_leaves[index]
                new_node_id = self.add_agent(task_id, new_node)
                new_node.topo_inputs.append(query_emb)
                leave_ids.append(new_node_id)
        else:
            parent_embs = []
            for parent_id in parent_ids:
                parent = agents[parent_id]
                parent_embs.append(parent.emb)
            parent_embs = torch.stack(parent_embs)

            #estart_time = time.time()
            leaf_desc_embs = []
            for leaf in potential_leaves:
                desc_emb = self.lm.embedding(leaf.agent_description).reshape(-1)
                leaf.desc_emb = desc_emb
                leaf_desc_embs.append(desc_emb)
            leaf_desc_embs = torch.stack(leaf_desc_embs, dim=0)
            #Encoding_Time.instance().value.append((estart_time, time.time()))

            #start_time = time.time()
            logits = self.leaf_predictor(parent_embs, leaf_desc_embs)
            k = min(self.max_agent_per_layer, logits.shape[0]) if self.max_agent_per_layer > 0 else logits.shape[0]
            topk_probs, topk_idxs = torch.topk(logits, k)
            for prob, index in zip(topk_probs.tolist(), topk_idxs.tolist()):
                if prob <= 0.5:  # topk 概率降序，之后只会更低
                    break
                src_index, dst_index = index // len(potential_leaves), index % len(potential_leaves)
                src_id = parent_ids[src_index]
                src_node = agents[src_id]
                new_node = potential_leaves[dst_index]
                if new_node.id is None:
                    new_node_id = self.add_agent(task_id, new_node)
                    leave_ids.append(new_node_id)
                self.add_edge(task_id, src_node, new_node)
                new_node.topo_inputs.append(src_node.emb)
        #Ageneration_Time.instance().value.append((start_time, time.time()))
        #Ageneration_Memory.instance().value.append(torch.cuda.max_memory_allocated(self.device)/1024**2)

    def link_prediction(
        self,
        task_id: str
    ):
        torch.cuda.reset_peak_memory_stats(self.device)
        #start_time = time.time()
        agents = self.task2agents[task_id]
        ancestor_ids = self.task2ancestors[task_id]
        leave_ids = self.task2leaves[task_id]

        new_nodes = [agents[leave_id] for leave_id in leave_ids]
        new_desc_embs = [n.desc_emb for n in new_nodes]
        new_desc_embs = torch.stack(new_desc_embs)
        new_topo_embs = None
        if self.agent_semantic != "wo_topo":
            new_topo_embs = torch.stack(
                [torch.mean(torch.stack(n.topo_inputs), dim=0) if n.topo_inputs else torch.zeros_like(n.desc_emb) for n
                 in new_nodes])
        new_embs = self.sagent_encoder(new_desc_embs, new_topo_embs)
        for i, n in enumerate(new_nodes):
            n.emb = new_embs[i, :]
        #Encoding_Time.instance().value.append((start_time, time.time()))

        #start_time = time.time()
        if not ancestor_ids:
            return
        ancestor_embs = []
        for ancestor_id in ancestor_ids:
            ancestor = agents[ancestor_id]
            ancestor_embs.append(ancestor.emb)
        ancestor_embs = torch.stack(ancestor_embs)

        leaf_embs = []
        for leave_id in leave_ids:
            leaf = agents[leave_id]
            leaf_embs.append(leaf.emb)
        leaf_embs = torch.stack(leaf_embs)

        logits = self.link_predictor(ancestor_embs, leaf_embs)
        N, M = len(ancestor_ids), len(leave_ids)
        if self.max_cross_edge_per_agent > 0:
            k = min(self.max_cross_edge_per_agent, N)
            logits_2d = logits.view(N, M).t()  
            topk_logits, topk_src = torch.topk(logits_2d, k, dim=1)  
            mask = topk_logits > 0.5  
            src_indexs = topk_src[mask]  
            dst_indexs = mask.nonzero(as_tuple=True)[0]  
            if src_indexs.shape[0] == 0:  # there is no connection
                return
        else:
            edgeindex = torch.where(logits > 0.5)[0]
            if edgeindex.shape[0] == 0:  # there is no connection
                return
            src_indexs, dst_indexs = torch.div(edgeindex, M,
                                               rounding_mode='trunc'), edgeindex % M
        for src_index, dst_index in zip(src_indexs, dst_indexs):
            src_id = ancestor_ids[src_index]
            src_node = agents[src_id]
            dst_id = leave_ids[dst_index]
            dst_node = agents[dst_id]
            self.add_edge(task_id, src_node, dst_node)
            dst_node.topo_inputs.append(src_node.emb)
        
        #Lgeneration_Time.instance().value.append((start_time, time.time()))
        #Lgeneration_Memory.instance().value.append(torch.cuda.max_memory_allocated(self.device)/1024**2)
        # dst_nodes = [agents[leave_id] for leave_id in leave_ids]
        # dst_desc_embs = [n.desc_emb for n in dst_nodes]
        # dst_desc_embs = torch.stack(dst_desc_embs)
        # dst_topo_embs = None
        # if self.agent_semantic != "wo_topo":
        #    dst_topo_embs = torch.stack([torch.mean(torch.stack(n.topo_inputs), dim=0) if n.topo_inputs else torch.zeros_like(n.desc_emb) for n in dst_nodes])
        # dst_embs = self.agent_encoder(dst_desc_embs, dst_topo_embs)
        # for i, n in enumerate(dst_nodes):
        #    n.emb = dst_embs[i, :]

    async def layer_execution(
        self,
        task_id: str,
        raw_inputs: Message,
    ):
        torch.cuda.reset_peak_memory_stats(self.device)
        current_tasks = []
        agents = self.task2agents[task_id]
        ancestor_ids = self.task2ancestors[task_id]
        parent_ids = self.task2parents[task_id]
        leave_ids = self.task2leaves[task_id]
        layers = self.task2layers[task_id]

        #start_time = time.time()
        for leave_id in leave_ids:
            current_tasks.append(asyncio.create_task(agents[leave_id].arun(raw_inputs, None)))
        await asyncio.gather(*current_tasks)
        layers.append(list(leave_ids))

        #Execution_Time.instance().value.append((start_time, time.time()))
        if self.agent_semantic != "wo_running":
            #start_time = time.time()
            dst_nodes = [agents[leave_id] for leave_id in leave_ids]
            dst_desc_embs = torch.stack([n.desc_emb for n in dst_nodes])
            dst_topo_embs = torch.stack(
                [torch.mean(torch.stack(n.topo_inputs), dim=0) if n.topo_inputs else torch.zeros_like(n.desc_emb) for n
                 in dst_nodes])
            dst_ouput_embs = self.lm.embedding([n.output[0].textual_output for n in dst_nodes])

            dst_embs = self.dagent_encoder(dst_desc_embs, dst_topo_embs, dst_ouput_embs)
            for i, n in enumerate(dst_nodes):
                n.emb = dst_embs[i, :]
                n.output_emb = dst_ouput_embs[i, :]
            #Encoding_Time.instance().value.append((start_time, time.time()))

        #Encoding_Memory.instance().value.append(torch.cuda.max_memory_allocated(self.device)/1024**2)
        # dont use parent_ids = self.current_ids, this is just a definition
        ancestor_ids.extend(parent_ids)
        parent_ids.clear()
        parent_ids.extend(leave_ids)
        leave_ids.clear()

    async def random_final_decision_prediction(
        self,
        log_probs: List[torch.Tensor],
        masks: List[torch.Tensor],
        task_id: str,
        raw_inputs: Optional[Message] = None,
    ):
        agents = self.task2agents[task_id]
        parent_ids = self.task2parents[task_id]
        leave_ids = self.task2leaves[task_id]

        final_decision = AgentRegistry.get(self.final_agent_class, self.domain, self.model_name)
        self.add_agent(task_id, final_decision)
        desc_emb = self.lm.embedding(final_decision.agent_description).reshape(-1)
        final_decision.desc_emb = desc_emb
        if raw_inputs is not None:
            query_emb = self.lm.embedding(raw_inputs.task).reshape(-1)
            final_decision.topo_inputs.append(query_emb)

        else:
            parent_embs = []
            for parent_id in parent_ids:
                parent = agents[parent_id]
                parent_embs.append(parent.emb)
            parent_embs = torch.stack(parent_embs)

            leaf_desc_embs = [final_decision.desc_emb]
            leaf_desc_embs = torch.stack(leaf_desc_embs, dim=0)
            logits = self.leaf_predictor(parent_embs, leaf_desc_embs)  # (N, 1)
            probs = logits

            mask = torch.bernoulli(probs).bool()

            log_probs_ = torch.where(
                mask,
                torch.log(probs + 1e-8).to(self.device),
                torch.log(1 - probs + 1e-8).to(self.device)
            )

            log_probs.extend(log_probs_)
            masks.append(mask)

            sampled_indices = mask.nonzero(as_tuple=True)[0].cpu().tolist()

            for i in sampled_indices:
                src_id = parent_ids[i]
                src_node = agents[src_id]
                self.add_edge(task_id, src_node, final_decision)
                final_decision.topo_inputs.append(src_node.emb)

            if not final_decision.topo_inputs:
                max_idx = torch.argmax(logits).item()
                #prob = logits[max_idx]
                #log_probs_[max_idx] = torch.log(prob + 1e-8)
                #mask[max_idx] = True
                src_id = parent_ids[max_idx]
                src_node = agents[src_id]
                self.add_edge(task_id, src_node, final_decision)
                final_decision.topo_inputs.append(src_node.emb)

        # if self.agent_semantic != "wo_topo":
        #    final_decision.topo_emb = torch.mean(torch.stack(final_decision.topo_inputs), dim=0)
        # final_decision.emb = self.agent_encoder(final_decision.desc_emb, final_decision.topo_emb)

        leave_ids.append(final_decision.id)
        self.task2decision[task_id] = final_decision

    async def random_leaf_prediction(
        self,
        log_probs: List[torch.Tensor],
        masks: List[torch.Tensor],
        task_id: str,
        raw_inputs: Optional[Message] = None,
    ):
        agents = self.task2agents[task_id]
        parent_ids = self.task2parents[task_id]
        leave_ids = self.task2leaves[task_id]
        potential_leaves = []
        for agent_name in self.agent_names:
            if agent_name in AgentRegistry.registry:
                agent = AgentRegistry.get(agent_name, self.domain, self.model_name)
                potential_leaves.append(agent)
            else:
                raise Exception(f"Cannot find {agent_name} in the list of registered agents "
                                f"({list(AgentRegistry.keys())})")

        if raw_inputs is not None:
            parent_emb = self.lm.embedding(raw_inputs.task)
            query_emb = parent_emb.reshape(-1)
            leaf_desc_embs = []
            for leaf in potential_leaves:
                desc_emb = self.lm.embedding(leaf.agent_description).reshape(-1)
                leaf.desc_emb = desc_emb
                leaf_desc_embs.append(desc_emb)
            leaf_desc_embs = torch.stack(leaf_desc_embs, dim=0)

            logits = self.leaf_predictor(parent_emb, leaf_desc_embs)  # shape: (1*M,) = (M,)
            probs = logits

            mask = torch.bernoulli(probs).bool()
            ones = mask.nonzero(as_tuple=True)[0]
            k = self.max_agent_per_layer if self.max_agent_per_layer > 0 else ones.shape[0]
            if ones.shape[0] > k:
                keep = ones[torch.randperm(ones.shape[0], device=ones.device)[:k]]
                mask = torch.zeros_like(mask)
                mask[keep] = True
            masks.append(mask)

            log_probs_ = torch.where(
                mask,
                torch.log(probs + 1e-8).to(self.device),
                torch.log(1 - probs + 1e-8).to(self.device)
            )
            log_probs.extend(log_probs_)

            sampled_indices = mask.nonzero(as_tuple=True)[0].cpu().tolist()
            if not sampled_indices:
                return

            for j in sampled_indices:
                new_node = potential_leaves[j]
                new_node_id = self.add_agent(task_id, new_node)
                new_node.topo_inputs.append(query_emb)
                leave_ids.append(new_node_id)
                
        else:
            parent_embs = []
            for parent_id in parent_ids:
                parent = agents[parent_id]
                parent_embs.append(parent.emb)
            parent_embs = torch.stack(parent_embs)

            leaf_desc_embs = []
            for leaf in potential_leaves:
                desc_emb = self.lm.embedding(leaf.agent_description).reshape(-1)
                leaf.desc_emb = desc_emb
                leaf_desc_embs.append(desc_emb)
            leaf_desc_embs = torch.stack(leaf_desc_embs, dim=0)

            logits = self.leaf_predictor(parent_embs, leaf_desc_embs)  # shape: (N*M,)
            probs = logits

            mask = torch.bernoulli(probs).bool()
            ones = mask.nonzero(as_tuple=True)[0]
            k = self.max_agent_per_layer if self.max_agent_per_layer > 0 else ones.shape[0]
            if ones.shape[0] > k:
                keep = ones[torch.randperm(ones.shape[0], device=ones.device)[:k]]
                mask = torch.zeros_like(mask)
                mask[keep] = True
            masks.append(mask)

            log_probs_tensor = torch.where(
                mask,
                torch.log(probs + 1e-8).to(self.device),
                torch.log(1 - probs + 1e-8).to(self.device)
            )
            log_probs.extend(log_probs_tensor.flatten())

            edgeindex = mask.nonzero(as_tuple=True)[0]
            if edgeindex.shape[0] == 0:
                return
            src_indexs, dst_indexs = torch.div(edgeindex, len(potential_leaves), rounding_mode='trunc'), edgeindex % len(potential_leaves)
            for src_index, dst_index in zip(src_indexs, dst_indexs):
                src_id = parent_ids[src_index]
                src_node = agents[src_id]
                new_node = potential_leaves[dst_index]
                if new_node.id is None:
                    new_node_id = self.add_agent(task_id, new_node)
                    leave_ids.append(new_node_id)
                self.add_edge(task_id, src_node, new_node)
                new_node.topo_inputs.append(src_node.emb)

    async def random_link_prediction(
        self,
        log_probs: List[torch.Tensor],
        masks: List[torch.Tensor],
        task_id: str
    ):
        agents = self.task2agents[task_id]
        ancestor_ids = self.task2ancestors[task_id]
        leave_ids = self.task2leaves[task_id]

        new_nodes = [agents[leave_id] for leave_id in leave_ids]
        new_desc_embs = [n.desc_emb for n in new_nodes]
        new_desc_embs = torch.stack(new_desc_embs)
        new_topo_embs = None
        if self.agent_semantic != "wo_topo":
            new_topo_embs = torch.stack(
                [torch.mean(torch.stack(n.topo_inputs), dim=0) if n.topo_inputs else torch.zeros_like(n.desc_emb) for n
                 in new_nodes])
        new_embs = self.sagent_encoder(new_desc_embs, new_topo_embs)
        for i, n in enumerate(new_nodes):
            n.emb = new_embs[i, :]

        if not ancestor_ids:
            return

        ancestor_embs = []
        for ancestor_id in ancestor_ids:
            ancestor = agents[ancestor_id]
            ancestor_embs.append(ancestor.emb)
        ancestor_embs = torch.stack(ancestor_embs)

        leaf_embs = []
        for leave_id in leave_ids:
            leaf = agents[leave_id]
            leaf_embs.append(leaf.emb)
        leaf_embs = torch.stack(leaf_embs)

        logits = self.link_predictor(ancestor_embs, leaf_embs)  # shape: (A*L,)
        probs = logits

        mask = torch.bernoulli(probs).bool()
        if self.max_cross_edge_per_agent > 0:
            k = self.max_cross_edge_per_agent
            mask_2d = mask.view(len(ancestor_ids), len(leave_ids))
            for j in range(mask_2d.shape[1]):
                ones = mask_2d[:, j].nonzero(as_tuple=True)[0]
                if ones.shape[0] > k:
                    keep = ones[torch.randperm(ones.shape[0], device=ones.device)[:k]]
                    col = torch.zeros_like(mask_2d[:, j])
                    col[keep] = True
                    mask_2d[:, j] = col
            mask = mask_2d.reshape(-1)
        masks.append(mask)

        log_probs_tensor = torch.where(
            mask,
            torch.log(probs + 1e-8).to(self.device),
            torch.log(1 - probs + 1e-8).to(self.device)
        )
        log_probs.extend(log_probs_tensor.flatten())

        edgeindex = mask.nonzero(as_tuple=True)[0]
        if edgeindex.shape[0] == 0:  # there is no connection
            return
        src_indexs, dst_indexs = torch.div(edgeindex, len(leave_ids), rounding_mode='trunc'), edgeindex % len(leave_ids)
        for src_index, dst_index in zip(src_indexs, dst_indexs):
            src_id = ancestor_ids[src_index]
            src_node = agents[src_id]
            dst_id = leave_ids[dst_index]
            dst_node = agents[dst_id]
            self.add_edge(task_id, src_node, dst_node)
            dst_node.topo_inputs.append(src_node.emb)

    async def simulated_final_decision_prediction(
        self,
        log_probs: List[torch.Tensor],
        masks: List[torch.Tensor],
        task_id: str,
        raw_inputs: Optional[Message] = None,
    ):
        agents = self.task2agents[task_id]
        parent_ids = self.task2parents[task_id]
        leave_ids = self.task2leaves[task_id]
        #layers = self.task2layers[task_id]

        #final_decision = AgentRegistry.get(self.final_agent_class, self.domain, self.model_name)
        #self.add_agent(task_id, final_decision)
        #desc_emb = self.lm.embedding(final_decision.agent_description).reshape(-1)
        #final_decision.desc_emb = desc_emb
        
        final_decision = self.task2decision[task_id]
        #desc_emb = final_decision.desc_emb
        #layers.append([final_decision.id])
        if raw_inputs is not None:
            query_emb = self.lm.embedding(raw_inputs.task).reshape(-1)
            final_decision.topo_inputs.append(query_emb)

        else:
            parent_embs = []
            for parent_id in parent_ids:
                parent = agents[parent_id]
                parent_embs.append(parent.emb)
            parent_embs = torch.stack(parent_embs)

            leaf_desc_embs = [final_decision.desc_emb]
            leaf_desc_embs = torch.stack(leaf_desc_embs, dim=0)

            logits = self.leaf_predictor(parent_embs, leaf_desc_embs)  # shape: (N*1,) = (N,)
            probs = logits

            mask = masks.pop(0)

            log_probs_ = torch.where(
                mask,
                torch.log(probs + 1e-8).to(self.device),
                torch.log(1 - probs + 1e-8).to(self.device)
            )

            log_probs.extend(log_probs_)

            sampled_indices = mask.nonzero(as_tuple=True)[0].cpu().tolist()

            for i in sampled_indices:
                src_id = parent_ids[i]
                src_node = agents[src_id]
                #self.add_edge(task_id, src_node, final_decision)
                final_decision.topo_inputs.append(src_node.emb)

            if not final_decision.topo_inputs:
                max_idx = torch.argmax(logits).item()
                #prob = logits[max_idx]
                #log_probs_[max_idx] = torch.log(prob + 1e-8)
                #mask[max_idx] = True
                src_id = parent_ids[max_idx]
                src_node = agents[src_id]
                #self.add_edge(task_id, src_node, final_decision)
                final_decision.topo_inputs.append(src_node.emb)

        # if self.agent_semantic != "wo_topo":
        #    final_decision.topo_emb = torch.mean(torch.stack(final_decision.topo_inputs), dim=0)
        # final_decision.emb = self.agent_encoder(final_decision.desc_emb, final_decision.topo_emb)

        leave_ids.append(final_decision.id)
        #self.task2decision[task_id] = final_decision

    async def simulated_leaf_prediction(
        self,
        log_probs: List[torch.Tensor],
        masks: List[torch.Tensor],
        layer_ids: List[str],
        task_id: str,
        raw_inputs: Optional[Message] = None,
    ):
        agents = self.task2agents[task_id]
        parent_ids = self.task2parents[task_id]
        leave_ids = self.task2leaves[task_id]
        potential_leaves = []
        for agent_name in self.agent_names:
            if agent_name in AgentRegistry.registry:
                agent = AgentRegistry.get(agent_name, self.domain, self.model_name)
                potential_leaves.append(agent)
            else:
                raise Exception(f"Cannot find {agent_name} in the list of registered agents "
                                f"({list(AgentRegistry.keys())})")

        if raw_inputs is not None:
            parent_emb = self.lm.embedding(raw_inputs.task)
            query_emb = parent_emb.reshape(-1)
            leaf_desc_embs = []
            for leaf in potential_leaves:
                desc_emb = self.lm.embedding(leaf.agent_description).reshape(-1)
                leaf.desc_emb = desc_emb
                leaf_desc_embs.append(desc_emb)
            leaf_desc_embs = torch.stack(leaf_desc_embs, dim=0)

            logits = self.leaf_predictor(parent_emb, leaf_desc_embs)  # shape: (1*M,) = (M,)
            probs = logits

            mask = masks.pop(0)

            log_probs_ = torch.where(
                mask,
                torch.log(probs + 1e-8).to(self.device),
                torch.log(1 - probs + 1e-8).to(self.device)
            )
            log_probs.extend(log_probs_)

            sampled_indices = mask.nonzero(as_tuple=True)[0].cpu().tolist()
            if not sampled_indices:
                return
            #for j in sampled_indices:
                #new_node = potential_leaves[j]
                #new_node_id = self.add_agent(task_id, new_node)
                #new_node.topo_inputs.append(query_emb)
                #leave_ids.append(new_node_id)
            for layer_id in layer_ids:
                new_node = agents[layer_id]
                new_node.topo_inputs.append(query_emb)
                
        else:
            parent_embs = []
            for parent_id in parent_ids:
                parent = agents[parent_id]
                parent_embs.append(parent.emb)
            parent_embs = torch.stack(parent_embs)

            leaf_desc_embs = []
            for leaf in potential_leaves:
                desc_emb = self.lm.embedding(leaf.agent_description).reshape(-1)
                leaf.desc_emb = desc_emb
                leaf_desc_embs.append(desc_emb)
            leaf_desc_embs = torch.stack(leaf_desc_embs, dim=0)

            logits = self.leaf_predictor(parent_embs, leaf_desc_embs)  # shape: (N*M,)
            probs = logits

            mask = masks.pop(0)

            log_probs_tensor = torch.where(
                mask,
                torch.log(probs + 1e-8).to(self.device),
                torch.log(1 - probs + 1e-8).to(self.device)
            )
            log_probs.extend(log_probs_tensor.flatten())

            edgeindex = mask.nonzero(as_tuple=True)[0]
            if edgeindex.shape[0] == 0:
                return

            src_indexs, dst_indexs = torch.div(edgeindex, len(potential_leaves), rounding_mode='trunc'), edgeindex % len(potential_leaves)
            dsts = {}
            for src_index, dst_index in zip(src_indexs, dst_indexs):
                src_id = parent_ids[src_index]
                src_node = agents[src_id]

                if dst_index not in dsts:
                    dsts[dst_index] = len(dsts)
                new_node_id = layer_ids[dsts[dst_index]]
                new_node = agents[new_node_id]
                #new_node = potential_leaves[dst_index]
                #if new_node.id is None:
                #    new_node_id = self.add_agent(task_id, new_node)
                #    leave_ids.append(new_node_id)
                #self.add_edge(task_id, src_node, new_node)
                new_node.topo_inputs.append(src_node.emb)
        leave_ids.clear()
        leave_ids.extend(layer_ids)

    async def simulated_link_prediction(
        self,
        log_probs: List[torch.Tensor],
        masks: List[torch.Tensor],
        task_id: str,
    ):
        agents = self.task2agents[task_id]
        ancestor_ids = self.task2ancestors[task_id]
        leave_ids = self.task2leaves[task_id]

        new_nodes = [agents[leave_id] for leave_id in leave_ids]
        new_desc_embs = [n.desc_emb for n in new_nodes]
        new_desc_embs = torch.stack(new_desc_embs)
        new_topo_embs = None
        if self.agent_semantic != "wo_topo":
            new_topo_embs = torch.stack(
                [torch.mean(torch.stack(n.topo_inputs), dim=0) if n.topo_inputs else torch.zeros_like(n.desc_emb) for n
                 in new_nodes])
        new_embs = self.sagent_encoder(new_desc_embs, new_topo_embs)
        for i, n in enumerate(new_nodes):
            n.emb = new_embs[i, :]

        if not ancestor_ids:
            return

        ancestor_embs = []
        for ancestor_id in ancestor_ids:
            ancestor = agents[ancestor_id]
            ancestor_embs.append(ancestor.emb)
        ancestor_embs = torch.stack(ancestor_embs)

        leaf_embs = []
        for leave_id in leave_ids:
            leaf = agents[leave_id]
            leaf_embs.append(leaf.emb)
        leaf_embs = torch.stack(leaf_embs)

        logits = self.link_predictor(ancestor_embs, leaf_embs)  # shape: (A*L,)
        probs = logits

        mask = masks.pop(0)

        log_probs_tensor = torch.where(
            mask,
            torch.log(probs + 1e-8).to(self.device),
            torch.log(1 - probs + 1e-8).to(self.device)
        )
        log_probs.extend(log_probs_tensor.flatten())

        edgeindex = mask.nonzero(as_tuple=True)[0]
        if edgeindex.shape[0] == 0:
            return

        src_indexs, dst_indexs = torch.div(edgeindex, len(leave_ids), rounding_mode='trunc'), edgeindex % len(leave_ids)
        for src_index, dst_index in zip(src_indexs, dst_indexs):
            src_id = ancestor_ids[src_index]
            src_node = agents[src_id]
            dst_id = leave_ids[dst_index]
            dst_node = agents[dst_id]
            #self.add_edge(task_id, src_node, dst_node)
            dst_node.topo_inputs.append(src_node.emb)
    
    async def simulated_layer_execution(
        self,
        task_id: str,
    ):
        agents = self.task2agents[task_id]
        ancestor_ids = self.task2ancestors[task_id]
        parent_ids = self.task2parents[task_id]
        leave_ids = self.task2leaves[task_id]

        #for leave_id in leave_ids:
        #    current_tasks.append(asyncio.create_task(agents[leave_id].arun(raw_inputs, None)))
        #await asyncio.gather(*current_tasks)

        if self.agent_semantic != "wo_running":
            # start_time = time.time()
            dst_nodes = [agents[leave_id] for leave_id in leave_ids]
            dst_desc_embs = torch.stack([n.desc_emb for n in dst_nodes])
            dst_topo_embs = torch.stack(
                [torch.mean(torch.stack(n.topo_inputs), dim=0) if n.topo_inputs else torch.zeros_like(n.desc_emb) for n
                 in dst_nodes])
            dst_ouput_embs = torch.stack([n.output_emb for n in dst_nodes])

            dst_embs = self.dagent_encoder(dst_desc_embs, dst_topo_embs, dst_ouput_embs)
            for i, n in enumerate(dst_nodes):
                n.emb = dst_embs[i, :]
            # Encoding_Time.instance().value.append((start_time, time.time()))

        ancestor_ids.extend(parent_ids)
        parent_ids.clear()
        parent_ids.extend(leave_ids)
        leave_ids.clear()
    
    async def random_darun(
        self,
        raw_inputs: Message,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], str, Message, int, int]:
        # before dynamic running, the encoder and decoders should be fine-tuned
        # prediction for agents with random sampling
        task_id = shortuuid.ShortUUID().random(length=4)
        while task_id in self.tasks:
            task_id = shortuuid.ShortUUID().random(length=5)
        self.tasks.append(task_id)
        self.task2ancestors[task_id] = []
        self.task2parents[task_id] = []
        self.task2leaves[task_id] = []
        self.task2layers[task_id] = []
        log_probs = []
        masks = []

        t = 0
        while t < self.max_length - 1:
            if t == 0:
                await self.random_leaf_prediction(log_probs, masks, task_id, raw_inputs)
                if not self.task2leaves[task_id]:
                    break
                if self.predict_cross_layer:
                    await self.random_link_prediction(log_probs, masks, task_id)
                await self.layer_execution(task_id, raw_inputs)
            else:
                await self.random_leaf_prediction(log_probs, masks, task_id, raw_inputs)
                if not self.task2leaves[task_id]:
                    break
                if self.predict_cross_layer:
                    await self.random_link_prediction(log_probs, masks, task_id)
                await self.layer_execution(task_id, raw_inputs)
            t += 1

        # prediction for final decision
        if t == 0:
            await self.random_final_decision_prediction(log_probs, masks, task_id, raw_inputs)
            await self.layer_execution(task_id, raw_inputs)
        else:
            await self.random_final_decision_prediction(log_probs, masks, task_id, None)
            if self.predict_cross_layer:
                await self.random_link_prediction(log_probs, masks, task_id)
            await self.layer_execution(task_id, raw_inputs)

        return log_probs, masks, task_id, self.task2decision[task_id].output, len(self.task2agents[task_id]), len(self.task2edgelist[task_id])

    async def simulated_darun(
        self,
        raw_inputs: Message,
        task_id:str,
        masks: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        self.task2ancestors[task_id] = []
        self.task2parents[task_id] = []
        self.task2leaves[task_id] = []
        log_probs = []
        layers = self.task2layers[task_id]
        for agent in self.task2agents[task_id].values():
            agent.topo_inputs = []         
            #if agent.output_emb is not None:
            #    agent.output_emb = agent.output_emb.detach()  # 切断旧图

        t = 0
        while t < self.max_length - 1:
            if t == 0:
                await self.simulated_leaf_prediction(log_probs, masks, layers[t], task_id, raw_inputs)
                if not self.task2leaves[task_id]:
                    break
                if self.predict_cross_layer:
                    await self.simulated_link_prediction(log_probs, masks, task_id)
                await self.simulated_layer_execution(task_id)
            else:
                await self.simulated_leaf_prediction(log_probs, masks, layers[t], task_id, raw_inputs)
                if not self.task2leaves[task_id]:
                    break
                if self.predict_cross_layer:
                    await self.simulated_link_prediction(log_probs, masks, task_id)
                await self.simulated_layer_execution(task_id)
            t += 1

        # prediction for final decision
        if t == 0:
            await self.simulated_final_decision_prediction(log_probs, masks, task_id, raw_inputs)
            await self.simulated_layer_execution(task_id)
        else:
            await self.simulated_final_decision_prediction(log_probs, masks, task_id, None)
            if self.predict_cross_layer:
                await self.simulated_link_prediction(log_probs, masks, task_id)
            await self.simulated_layer_execution(task_id)
        
        return log_probs

    async def darun(
        self,
        raw_inputs: Message,
    ) -> Message:
        # before dynamic running, the encoder and decoders should be fine-tuned and RL-trained (optional)
        # inference for dynamic MAS building and execution
       
        with torch.no_grad():
            task_id = shortuuid.ShortUUID().random(length=4)
            while task_id in self.tasks:
                task_id = shortuuid.ShortUUID().random(length=5)
            self.tasks.append(task_id)
            self.task2ancestors[task_id] = []
            self.task2parents[task_id] = []
            self.task2leaves[task_id] = []

            t = 0
            while t < self.max_length - 1:
                if t == 0:
                    self.leaf_prediction(task_id, raw_inputs)
                    if not self.task2leaves[task_id]:
                        break
                    if self.predict_cross_layer:
                        self.link_prediction(task_id)
                    await self.layer_execution(task_id, raw_inputs)
                else:
                    self.leaf_prediction(task_id)
                    if not self.task2leaves[task_id]:
                        break
                    if self.predict_cross_layer:
                        self.link_prediction(task_id)
                    await self.layer_execution(task_id, raw_inputs)
                t += 1

            # prediction for final decision
            if t == 0:
                self.final_decision_prediction(task_id, raw_inputs)
                await self.layer_execution(task_id, raw_inputs)
            else:
                self.final_decision_prediction(task_id, None)
                if self.predict_cross_layer:
                    self.link_prediction(task_id)
                await self.layer_execution(task_id, raw_inputs)

            #print("The number of agents", len(self.task2agents[task_id]))
            #print("The number of edges", len(self.task2edgelist[task_id]))
            Nagents.instance().value.append(len(self.task2agents[task_id]))
            Nedges.instance().value.append(len(self.task2edgelist[task_id]))
            return self.task2decision[task_id].output

    async def sarun(
        self,
        raw_inputs: Message,
        agents: Dict[str, Agent],
        edgelist: List[Tuple[str, str]],
        final_decision: Agent,
    ):
        # running with a static topology
        # for supervised dataset generation
        task_id = shortuuid.ShortUUID().random(length=4)
        while task_id in self.tasks:
            task_id = shortuuid.ShortUUID().random(length=5)

        assert len(agents) > 0, f"Please assign agents to task {task_id}"
        assert final_decision.id in agents, f"The final decision {final_decision.id} should be added into self.agents {list(agents.keys())} in task {task_id}"

        self.tasks.append(task_id)
        self.task2agents[task_id] = agents
        self.task2decision[task_id] = final_decision

        for src_id, dst_id in edgelist:
            self.add_edge(task_id, agents[src_id], agents[dst_id])

        current_tasks = []
        in_degree = {agent_id: len(agents[agent_id].predecessors) for agent_id in agents.keys()}
        current_agent_ids = [agent_id for agent_id, deg in in_degree.items() if deg == 0]

        for current_agent_id in current_agent_ids:
            current_tasks.append(asyncio.create_task(agents[current_agent_id].arun(raw_inputs)))

        while current_tasks:
            await asyncio.gather(*current_tasks)
            current_tasks = []
            next_agent_ids = []

            for current_agent_id in current_agent_ids:
                current_agent = agents[current_agent_id]
                for successor in current_agent.successors:
                    in_degree[successor.id] -= 1
                    if in_degree[successor.id] == 0:
                        current_tasks.append(asyncio.create_task(successor.arun(raw_inputs)))
                        next_agent_ids.append(successor.id)
            current_agent_ids = next_agent_ids

        return self.task2decision[task_id].output