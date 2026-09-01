from typing import List, Dict, Tuple

def edge_static(
    edge_index: List[Tuple[str, str]]
) -> Tuple[int, int]:
    all_node_ids = set()
    adj = dict()
    in_degree = dict()
    for src, dst in edge_index:
        all_node_ids.add(src)
        all_node_ids.add(dst)
        if src not in adj:
            adj[src] = []
        adj[src].append(dst)
        if dst not in in_degree:
            in_degree[dst] = 0
        in_degree[dst] += 1

    for nid in all_node_ids:
        if nid not in in_degree:
            in_degree[nid] = 0

    layers_id = []
    queue = [nid for nid, deg in in_degree.items() if deg == 0]
    while queue:
        cur_layer_ids = list(set(queue))
        layers_id.append(cur_layer_ids)
        next_queue = []
        for nid in cur_layer_ids:
            if nid not in adj:
                continue
            for neighbor in adj[nid]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    next_queue.append(neighbor)
        queue = next_queue

    node_id_to_layer = {}
    for layer_idx, node_ids in enumerate(layers_id):
        for nid in node_ids:
            node_id_to_layer[nid] = layer_idx

    inter_cnt = 0
    cross_cnt = 0
    for src_id, dst_id in edge_index:
        src_l = node_id_to_layer[src_id]
        dst_l = node_id_to_layer[dst_id]
        gap = dst_l - src_l
        if gap == 1:
            inter_cnt += 1
        elif gap > 1:
            cross_cnt += 1
    return inter_cnt, cross_cnt

def dataset_edge_static(
    textgraphs: List[Dict],
):
    total_edges = 0
    total_inter_layer_edges = 0
    total_cross_layer_edges = 0

    for graph in textgraphs:
        graph_edges = graph["edgeindex"]
        g_inter, g_cross = edge_static(graph_edges)
        total_edges += len(graph_edges)
        total_inter_layer_edges += g_inter
        total_cross_layer_edges += g_cross

    print(f"Total edges: {total_edges} | Inter-layer edges: {total_inter_layer_edges} | Cross-layer edges: {total_cross_layer_edges}")
    return total_edges, total_inter_layer_edges, total_cross_layer_edges