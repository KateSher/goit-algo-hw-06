import heapq
from collections import deque
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx


def build_graph() -> nx.Graph:
    # Транспортна мережа (вага ребра = хвилини)
    g = nx.Graph()

    edges = [
        ("Вокзал", "Ринок", 10),
        ("Ринок", "Музей", 6),
        ("Музей", "Парк", 6),
        ("Парк", "Житловий_масив", 14),
        ("Житловий_масив", "ТЦ", 11),
        ("ТЦ", "Аеропорт", 20),
        ("Парк", "Лікарня", 7),
        ("Лікарня", "Аеропорт", 18),
        ("Парк", "Центр", 5),
        ("Ринок", "Центр", 4),
        ("Вокзал", "Центр", 8),
        ("Центр", "Університет", 6),
        ("Університет", "ТЦ", 8),
        ("Університет", "Лікарня", 9),
    ]

    for u, v, w in edges:
        g.add_edge(u, v, weight=w)

    return g


def visualize_graph(g: nx.Graph, out_png: str = "transport_graph.png") -> None:
    pos = nx.spring_layout(g, seed=42)

    plt.figure(figsize=(12, 7))
    nx.draw(g, pos, with_labels=True, node_size=1600, font_size=10)

    edge_labels = nx.get_edge_attributes(g, "weight")
    nx.draw_networkx_edge_labels(g, pos, edge_labels=edge_labels, font_size=9)

    plt.title("Транспортна мережа (вага ребра = хвилини)")
    plt.axis("off")
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.show()


def task1_analyze(g: nx.Graph) -> None:
    print("Завдання 1: аналіз графа")
    print("-" * 60)
    print(f"[i] Кількість вершин: {g.number_of_nodes()}")
    print(f"[i] Кількість ребер:   {g.number_of_edges()}")
    print("[i] Ступені вершин:")
    for node, deg in sorted(g.degree(), key=lambda x: x[0]):
        print(f"    - {node}: {deg}")
    print("-" * 60)


def bfs_path(g: nx.Graph, start: str, goal: str) -> Optional[list[str]]:
    # BFS (Breadth-First Search): шлях з мінімальною кількістю ребер у незваженому графі
    q = deque([start])
    parent: dict[str, Optional[str]] = {start: None}

    while q:
        v = q.popleft()
        if v == goal:
            break

        for nb in g.neighbors(v):  # порядок залежить від порядку додавання ребер
            if nb not in parent:
                parent[nb] = v
                q.append(nb)

    if goal not in parent:
        return None

    path: list[str] = []
    cur: Optional[str] = goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path


def dfs_path(g: nx.Graph, start: str, goal: str) -> Optional[list[str]]:
    # DFS (Depth-First Search): перший знайдений шлях, залежить від порядку обходу сусідів
    stack = [start]
    parent: dict[str, Optional[str]] = {start: None}

    while stack:
        v = stack.pop()
        if v == goal:
            break

        nbs = list(g.neighbors(v))
        # reversed() — щоб ітеративний DFS поводився ближче до рекурсивного (через стек)
        for nb in reversed(nbs):
            if nb not in parent:
                parent[nb] = v
                stack.append(nb)

    if goal not in parent:
        return None

    path: list[str] = []
    cur: Optional[str] = goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path


def task2_bfs_vs_dfs(g: nx.Graph, start: str, goal: str) -> None:
    print("\nЗавдання 2: BFS vs DFS (пошук шляху)")
    print("-" * 60)
    print(f"[i] Старт: {start}")
    print(f"[i] Фініш: {goal}")

    p_bfs = bfs_path(g, start, goal)
    p_dfs = dfs_path(g, start, goal)

    print(f"BFS шлях: {p_bfs}")
    print(f"DFS шлях: {p_dfs}")
    print("[i] Пояснення: BFS зазвичай дає шлях з мінімальною кількістю ребер, DFS залежить від порядку обходу.")
    print("-" * 60)


def dijkstra(g: nx.Graph, source: str) -> tuple[dict[str, float], dict[str, Optional[str]]]:
    # Дейкстра
    dist: dict[str, float] = {n: float("inf") for n in g.nodes}
    prev: dict[str, Optional[str]] = {n: None for n in g.nodes}

    dist[source] = 0.0
    heap: list[tuple[float, str]] = [(0.0, source)]
    visited: set[str] = set()

    while heap:
        d, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)

        for v, attrs in g[u].items():
            w = float(attrs.get("weight", 1))
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))

    return dist, prev


def build_path(prev: dict[str, Optional[str]], target: str) -> list[str]:
    path: list[str] = []
    cur: Optional[str] = target
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path


def print_dijkstra_table(dist_all: dict[str, dict[str, int]], nodes: list[str], labels: dict[str, str]) -> None:
    COL_W = 11
    ROW_W = 14

    def fit(s: str, w: int) -> str:
        return s if len(s) <= w else (s[: w - 1] + "~")

    print("\nЗавдання 3: найкоротші відстані (Дейкстра), хв")
    total_w = ROW_W + 1 + COL_W * len(nodes)
    print("-" * total_w)

    header = " " * ROW_W + "|" + "".join(f"{fit(labels[n], COL_W):>{COL_W}}" for n in nodes)
    print(header)
    print("-" * total_w)

    for u in nodes:
        row_name = fit(labels[u], ROW_W)
        row = f"{row_name:<{ROW_W}}|" + "".join(f"{dist_all[u][v]:>{COL_W}}" for v in nodes)
        print(row)

    print("-" * total_w)


def task3_all_pairs_dijkstra(g: nx.Graph, example_start: str, example_goal: str) -> None:
    nodes = list(g.nodes)

    # короткі підписи тільки для таблиці
    labels = {
        "Аеропорт": "Аероп.",
        "Вокзал": "Вокзал",
        "Житловий_масив": "Житл.Мас.",
        "Лікарня": "Лікарня",
        "Музей": "Музей",
        "Парк": "Парк",
        "Ринок": "Ринок",
        "ТЦ": "ТЦ",
        "Університет": "Універ.",
        "Центр": "Центр",
    }

    dist_all: dict[str, dict[str, int]] = {}
    for s in nodes:
        dist_s, _ = dijkstra(g, s)
        dist_all[s] = {t: int(dist_s[t]) for t in nodes}

    print_dijkstra_table(dist_all, nodes, labels)

    # приклад маршруту
    dist_s, prev = dijkstra(g, example_start)
    path = build_path(prev, example_goal)

    print("\nПриклад (Дейкстра): найкоротший маршрут")
    print(f"[i] {example_start} -> {example_goal}: {path}, час = {int(dist_s[example_goal])} хв")


def main() -> None:
    g = build_graph()

    # 1) аналіз + візуалізація
    task1_analyze(g)
    visualize_graph(g)

    # 2) BFS vs DFS (шлях у незваженому сенсі)
    task2_bfs_vs_dfs(g, start="Вокзал", goal="Аеропорт")

    # 3) Дейкстра (найкоротші відстані за вагами)
    task3_all_pairs_dijkstra(g, example_start="Вокзал", example_goal="Аеропорт")


if __name__ == "__main__":
    main()