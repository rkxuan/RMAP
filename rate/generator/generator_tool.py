import re
from collections import deque
from typing import List, Tuple


def match_agents(text: str) -> Tuple[List[str], List[str]]:
    pattern = re.compile(r"Agent \d+:\s*\(\s*([A-Za-z]+)\s*,\s*([^\W_]+)\s*\)")
    matches = pattern.findall(text)
    return [m[0] for m in matches], [m[1] for m in matches]

def match_connections(text: str) -> List[Tuple[str, str]]:
    pattern = re.compile(r"Connection \d+:\s*([^\W_]+)\s*->\s*([^\W_]+)")
    matches = pattern.findall(text)
    return [(s, t) for s, t in matches]

def check_false_agent(
        generated_agents: List[str],
        real_agents: List[str],
        real_final_decision: str,
) -> str:
    failure_begin = "These instantiated agents do not belong to the provided agent classes: "
    false_agents = set()
    for generated_agent in generated_agents:
        if generated_agent not in real_agents and generated_agent != real_final_decision:
            false_agents.add(generated_agent)

    false_agent_desc = ""
    for false_agent in false_agents:
        false_agent_desc += f"{false_agent} "

    if false_agent_desc:
        return failure_begin + false_agent_desc
    else:
        return ""

def check_false_edge(
    generated_ids: List[str],
    generated_edges: List[Tuple[str, str]],
):
    failure_begin = f"The ids of agents you generate are: {generated_ids}. But these connections contain additional agent ids: "
    false_edges = set()
    for (src, dst) in generated_edges:
        if src not in generated_ids or dst not in generated_ids:
            false_edges.add((src, dst))

    false_edge_desc = ""
    for false_edge in false_edges:
        false_edge_desc += f"{false_edge} "

    if false_edge_desc:
        return failure_begin + false_edge_desc
    else:
        return ""


def check_final_decision(
        generated_agents: List[str],
        generated_ids: List[str],
) -> Tuple[str, str]:
    final_decision_id = []
    for generated_agent, generated_id in zip(generated_agents, generated_ids):
        if generated_agent == "SystemDecision":
            final_decision_id.append(generated_id)

    if len(final_decision_id) == 1:
        return "", final_decision_id[0]
    elif len(final_decision_id) == 0:
        return "You did not instantiate SystemDecision.", ""
    else:
        return f"The number of SystemDecision must be 1, but you generate {len(final_decision_id)} SystemDecision.", ""


def check_final_decision_to(
        final_decision_id: str,
        genereted_edges: List[Tuple[str, str]],
) -> str:
    failure_begin = f"The final decision (id {final_decision_id}) has no successor, but generated connections include: "
    false_edges = set()
    for (src, dst) in genereted_edges:
        if src == final_decision_id:
            false_edges.add((src, dst))

    false_edge_desc = ""
    for false_edge in false_edges:
        false_edge_desc += f"{false_edge} "

    if false_edge_desc:
        return failure_begin + false_edge_desc
    else:
        return ""


def check_to_final_decision(
        final_decision_id: str,
        generated_edges: List[Tuple[str, str]],
):
    failure_begin = f"All agents must have a path converging to final decision(id {final_decision_id}). The following agent ids cannot reach the final decision: "

    all_nodes = set()
    for src, dst in generated_edges:
        all_nodes.add(src)
        all_nodes.add(dst)
    if not all_nodes:
        return ""

    reverse_graph = {}
    for node in all_nodes:
        reverse_graph[node] = []
    for src, dst in generated_edges:
        reverse_graph[dst].append(src)

    reachable = set()
    queue = [final_decision_id]
    reachable.add(final_decision_id)

    while queue:
        curr = queue.pop(0)
        for prev_node in reverse_graph[curr]:
            if prev_node not in reachable:
                reachable.add(prev_node)
                queue.append(prev_node)

    unreachable_nodes = all_nodes - reachable
    if not unreachable_nodes:
        return ""

    unreachable_desc = " ".join(f"{n}" for n in unreachable_nodes)
    return failure_begin + unreachable_desc


def check_cycles(
    generated_edges: List[Tuple[str, str]],
):
    failure_begin = "The communication topology contains a cycle, the cyclic path found: "

    adj = {}
    all_nodes = set()
    for src, dst in generated_edges:
        if src not in adj:
            adj[src] = []
        adj[src].append(dst)
        all_nodes.add(src)
        all_nodes.add(dst)

    color = {node: 0 for node in all_nodes}
    cycle_path = []
    has_cycle = False

    def dfs(node: str, path: list):
        nonlocal has_cycle, cycle_path
        if has_cycle:
            return
        if color[node] == 1:
            idx = path.index(node)
            cycle_path = path[idx:] + [node]
            has_cycle = True
            return
        if color[node] == 2:
            return

        color[node] = 1
        path.append(node)
        for neighbor in adj.get(node, []):
            dfs(neighbor, path)
        path.pop()
        color[node] = 2

    for start_node in all_nodes:
        if color[start_node] == 0 and not has_cycle:
            dfs(start_node, [])

    if has_cycle:
        path_str = " -> ".join(cycle_path)
        return failure_begin + path_str
    return ""


def check_layerwise_repeat(
    generated_agents: List[str],
    generated_ids: List[str],
    generated_edges: List[Tuple[str, str]],
) -> str:

    failure_begin = "There are multiple instances of the same agent class within a single logical layer: "
    id_to_class = {aid: cls for cls, aid in zip(generated_agents, generated_ids)}
    all_nodes = set(generated_ids)

    forward_adj = {}
    in_degree = {node: 0 for node in all_nodes}
    for src, dst in generated_edges:
        if src not in forward_adj:
            forward_adj[src] = []
        forward_adj[src].append(dst)
        in_degree[dst] += 1

    layer_level = {node: -1 for node in all_nodes}
    q = deque()
    for node in all_nodes:
        if in_degree[node] == 0:
            layer_level[node] = 0
            q.append(node)

    while q:
        curr = q.popleft()
        for neighbor in forward_adj.get(curr, []):
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                layer_level[neighbor] = layer_level[curr] + 1
                q.append(neighbor)

    layer_group = {}
    for aid in all_nodes:
        lvl = layer_level[aid]
        if lvl == -1:
            continue
        cls = id_to_class[aid]
        if lvl not in layer_group:
            layer_group[lvl] = []
        layer_group[lvl].append((cls, aid))

    # 4. 遍历每层，查找同一层重复Class
    error_info = []
    for depth, item_list in layer_group.items():
        class_record = {}
        for cls_name, aid in item_list:
            if cls_name not in class_record:
                class_record[cls_name] = []
            class_record[cls_name].append(aid)
        for cls, id_list in class_record.items():
            if len(id_list) >= 2:
                id_str = ",".join(id_list)
                error_info.append(f"Layer {depth}: Class {cls}, duplicate ids [{id_str}]")

    if not error_info:
        return ""
    return failure_begin + "; ".join(error_info)