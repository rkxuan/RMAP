import os
import math
import time
import json
import asyncio
import shortuuid
from typing import Optional, Dict, List, Tuple, Any, Iterator

from rate.system import System, Message, Agent
from rate.llm import LLMRegistry, LLM
from rate.llm.format import LLM_Message
from rate.environment.prompt import PromptSetRegistry, PromptSet
from rate.environment.agents.agent_registry import AgentRegistry
from rate.environment.tools.reader.readers import JSONLReader
from rate.generator.generator_prompt import generation_prompt
from rate.generator.generator_tool import match_agents, match_connections
from rate.generator.generator_tool import check_false_agent, check_false_edge
from rate.generator.generator_tool import check_final_decision, check_final_decision_to, check_to_final_decision
from rate.generator.generator_tool import check_cycles, check_layerwise_repeat

class GraphData:
    def __init__(
        self,
        index: Optional[int] = None,
        query: Optional[str] = None,
        nodes: Optional[List[Tuple[str, str, str, str]]] = None,
        edgeindex: Optional[List[Tuple[str, str]]] = None
    ):
        self.index = index
        self.query = query
        self.nodes = nodes if nodes is not None else []
        self.edgeindex = edgeindex if edgeindex is not None else []

    def to_dict(self):
        return {
            "index": self.index,
            "query": self.query,
            "nodes": [list(node) for node in self.nodes],
            "edgeindex": [list(edge) for edge in self.edgeindex],
        }

    def data2jsonl(
        self,
        file_path: str
    ):
        with open(file_path, "a", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)
            f.write("\n")
        print(f"Graph {self.index} saved to {file_path}")

class Generator:
    def __init__(
        self,
        domain: str,
        system: System,
        system_model_name:str,
        generating_model_name: str,
        agent_names: List[str],
        final_agent_class: str,
        save_folder_path: str,
        evaluator: Any,
        ngeneration: int = 300,
        simulate: bool = False,
    ):
        # domain str: the domain of task
        # model_name: LLM backbone for agents and generator
        # save_folder_path: folder path where we save train sets

        self.domain = domain
        self.system = system
        self.system_model_name = system_model_name
        self.generating_model_name = generating_model_name
        agent_pool = [AgentRegistry.get(agent, self.domain, self.system_model_name) for agent in agent_names]
        final_agent = AgentRegistry.get(final_agent_class, self.domain, self.system_model_name)
        self.agents = agent_names
        self.final_agent = final_agent_class
        self.agents_info = [(agent.agent_name, agent.agent_description) for agent in agent_pool]
        self.final_agent_info = (final_agent.agent_name, final_agent.agent_description)
        self.save_folder_path = save_folder_path
        self.evaluator = evaluator
        self.ngeneration = ngeneration
        self.simulate = simulate

    async def generate_system_for_query(
        self,
        i_record: int,
        record: Any,  # contain query and answer
    ) -> GraphData:
        graphdata = GraphData(i_record)
        llm = LLMRegistry.get(self.generating_model_name)
        raw_inputs = self.evaluator.record_to_input(record)
        query = raw_inputs.task

        t = 0
        type_errors = 2
        previous_incorrect_generation = None
        failure_reason = None
        failed_running_log = None
  
        while t < 3:  # four generation, if not success, then quit
            t += 1
            start_time = time.time()
            system_prompt, user_prompt = generation_prompt(self.domain, query, self.agents_info, self.final_agent_info,
                                                           type_errors, previous_incorrect_generation, failure_reason, failed_running_log)
            llm_message = [LLM_Message(role="system", content=system_prompt),
                           LLM_Message(role="user", content=user_prompt)] 
            response = await llm.agen(llm_message, temperature=0.2)
    
            #print("LLM response:")
            #print(response)

            generated_agents_class, generated_agents_id = match_agents(response)
            edgeindex = match_connections(response)
            #print("Generated Agents:")
            #print(generated_agents_class)
            #print("Generated IDs:")
            #print(generated_agents_id)
            #print("edgeindex:")
            #print(edgeindex)
            #raise ValueError("check")
            agents = {}
            final_decision = None

            type_falses = []
            check = check_false_agent(generated_agents_class, self.agents, self.final_agent)
            if check:
                type_falses.append(check)
            check = check_false_edge(generated_agents_id, edgeindex)
            if check:
                type_falses.append(check)
            check, final_decision_id = check_final_decision(generated_agents_class, generated_agents_id)
            if check:
                type_falses.append(check)
            else:
                check_to = check_final_decision_to(final_decision_id, edgeindex)
                if check_to:
                    type_falses.append(check_to)
                to_check = check_to_final_decision(final_decision_id, edgeindex)
                if to_check:
                    type_falses.append(to_check)
            check = check_cycles(edgeindex)
            if check:
                type_falses.append(check)
            
            if len(type_falses)==0:
                check = check_layerwise_repeat(generated_agents_class, generated_agents_id, edgeindex)
                if check:
                    type_falses.append(check)

            failure_reason = ""
            for i, false in enumerate(type_falses):
                failure_reason += f"({i}) {false}\n"

            if failure_reason:
                print(f"id: {i_record} | generation {t} | time: {time.time() - start_time:.3f} | failure reason: {failure_reason}")
                previous_incorrect_generation = response
                type_errors = 1
                continue

            for generated_agent_class, generated_id in zip(generated_agents_class, generated_agents_id):
                agent = AgentRegistry.get(generated_agent_class, self.domain, self.system_model_name)
                agents[generated_id] = agent
                agent.get_id(generated_id)
                if generated_agent_class == "SystemDecision":
                    final_decision = agent
            answer = await self.system.sarun(raw_inputs, agents, edgeindex, final_decision)
            is_correct, exec_log = self.evaluator.evaluate_answer(answer, record)

            if is_correct:
                print(f"id: {i_record} | generation {t} | time: {time.time() - start_time:.3f} | success")
                nodes = []
                for agent_id, agent in agents.items():
                    agent_output = "\n".join(o.textual_output for o in agent.output if not o.EOF)
                    nodes.append((agent_id, agent.agent_name, agent.agent_description, agent_output))
                graphdata = GraphData(i_record, query, nodes, edgeindex)
                break
            else:
                print(f"id: {i_record} | generation {t} | time: {time.time() - start_time:.3f} | failure reason: false answer")
                previous_incorrect_generation = response
                failure_reason = exec_log
                failed_running_log = ""
                for agent_id, agent in agents.items():
                    agent_output = "\n".join(o.textual_output for o in agent.output if not o.EOF)
                    failed_running_log += f"Agent class: {agent.agent_name}; id: {agent_id}; output: {agent_output}\n"
                    type_errors = 0
                continue

        """
        # Do not use this! Because the models will learn to end the generation earlier.
        if t == 4 and graphdata.query is None:
            agents = {}
            agent = AgentRegistry.get("SystemDecision", self.domain, self.system_model_name)
            agent_id = shortuuid.ShortUUID().random(length=4)
            agents[agent_id] = agent
            agent.id = agent_id
            final_decision = agent
            edgeindex = []
            answer = await self.system.sarun(raw_inputs, agents, edgeindex, final_decision)
            is_correct, exec_log = self.evaluator.evaluate_answer(answer, record)
            if is_correct:
                print(f"id: {i_record} | Only SystemDecision success")
                nodes = []
                for agent_id, agent in agents.items():
                    agent_output = "\n".join(o.textual_output for o in agent.output if not o.EOF)
                    nodes.append((agent_id, agent.agent_name, agent.agent_description, agent_output))
                graphdata = GraphData(i_record, query, nodes, edgeindex)
            else:
                print(f"id: {i_record} | Only SystemDecision fail")
        """

        return graphdata

    async def generate_systems(
        self,
        train_dataset: List[Any],
        batch_size: int = 8,
    ):
        folder_path = os.path.join(self.save_folder_path, self.domain)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        if self.simulate:
            i_generated = []
        else:
            i_generated = []
            file_path = os.path.join(folder_path, self.system_model_name + "_train_dynamic.jsonl")
            if os.path.exists(file_path):  # have generated before
                generated_graphs = JSONLReader.parse_file(file_path)
                i_generated = [data["index"] for data in generated_graphs]

        length = min(len(train_dataset), self.ngeneration)

        def eval_loader(batch_size: int) -> Iterator[Tuple[List[int], List[Any]]]:
            records = []
            i_records = []
            for i_record in range(length):
                if i_record not in i_generated:  # this record is not generated
                    i_records.append(i_record)
                    records.append(train_dataset[i_record])
                if len(records) >= batch_size:
                    yield i_records, records
                    i_records = []
                    records = []
            if len(records) > 0:
                yield i_records, records
            return

        num_batches = int(math.ceil((length-len(i_generated)) / batch_size))
        for i_batch, (i_record_batch, record_batch) in enumerate(eval_loader(batch_size=batch_size)):
            print(f"Train data generation batch: {i_batch + 1}/{num_batches}")
            self.system.flush()
            start_ts = time.time()
            tasks = []
            for i_record, record in zip(i_record_batch, record_batch):
                tasks.append(self.generate_system_for_query(i_record, record))
            graph_datas = await asyncio.gather(*tasks)
            if self.simulate:
                continue
            else:
                for graph in graph_datas:
                    graph.data2jsonl(file_path)
            print("time: {:.3f}".format(time.time() - start_ts))