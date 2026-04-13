"""路网路径规划工具：距离计算、图构建和Dijkstra最短路。"""

import heapq
import math


def haversine_distance_m(point_a, point_b):
    """计算两点球面距离（米）。point格式: {'lng': float, 'lat': float}"""
    lat1 = math.radians(float(point_a['lat']))
    lon1 = math.radians(float(point_a['lng']))
    lat2 = math.radians(float(point_b['lat']))
    lon2 = math.radians(float(point_b['lng']))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return 6371000 * c


def dijkstra_shortest_path(node_ids, edges, start_id, end_id, directed=False):
    """
    使用Dijkstra算法求最短路径。

    参数:
    - node_ids: 节点id列表
    - edges: [{'from': 'A', 'to': 'B', 'cost': 0.2, ...}, ...]
    - start_id/end_id: 起终点节点id
    - directed: 是否有向图
    """
    adjacency = {node_id: [] for node_id in node_ids}

    for edge in edges:
        frm = edge['from']
        to = edge['to']
        cost = float(edge['cost'])

        if frm not in adjacency or to not in adjacency:
            continue

        adjacency[frm].append((to, cost, edge))
        if not directed:
            adjacency[to].append((frm, cost, edge))

    dist = {node_id: float('inf') for node_id in node_ids}
    prev = {node_id: None for node_id in node_ids}
    prev_edge = {node_id: None for node_id in node_ids}

    dist[start_id] = 0.0
    heap = [(0.0, start_id)]

    while heap:
        cur_dist, cur_node = heapq.heappop(heap)
        if cur_dist > dist[cur_node]:
            continue
        if cur_node == end_id:
            break

        for next_node, edge_cost, edge_obj in adjacency[cur_node]:
            new_dist = cur_dist + edge_cost
            if new_dist < dist[next_node]:
                dist[next_node] = new_dist
                prev[next_node] = cur_node
                prev_edge[next_node] = edge_obj
                heapq.heappush(heap, (new_dist, next_node))

    if dist[end_id] == float('inf'):
        return {
            'found': False,
            'path_node_ids': [],
            'path_edges': [],
            'total_cost': None,
        }

    path_node_ids = []
    path_edges = []
    cur = end_id
    while cur is not None:
        path_node_ids.append(cur)
        edge = prev_edge[cur]
        if edge is not None:
            path_edges.append(edge)
        cur = prev[cur]

    path_node_ids.reverse()
    path_edges.reverse()

    return {
        'found': True,
        'path_node_ids': path_node_ids,
        'path_edges': path_edges,
        'total_cost': dist[end_id],
    }


