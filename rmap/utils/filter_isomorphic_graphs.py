from typing import List, Dict
import networkx as nx
from networkx.algorithms.graph_hashing import weisfeiler_lehman_graph_hash

def filtering_graphs(datas: List[Dict]) -> List[Dict]:
    graph_hashs = []
    filtered_datas = []
    for graph in datas:
        G = nx.Graph()
        nodes = graph["nodes"]
        edgeindex = graph["edgeindex"]

        for (node_id, node_class, _, _) in nodes:
            G.add_node(node_id, label=node_class)

        for (src, dst) in edgeindex:
            G.add_edge(src, dst)

        graph_hash = weisfeiler_lehman_graph_hash(G, node_attr="label")
        if graph_hash in graph_hashs:
            continue
        else:
            graph_hashs.append(graph_hash)
            filtered_datas.append(graph)
    return filtered_datas