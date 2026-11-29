import networkx as nx
import numpy as np
import pandas as pd

from scipy.stats import spearmanr, kendalltau
from IPython.display import display
from pathlib import Path
import urllib.request

# Налаштування відображення підсумкових таблиць
pd.set_option("display.max_colwidth", None)
pd.set_option("display.max_columns", None)

# Визначення шляхів до каталогу проєкту та наборів даних
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

def calculate_adaptive_weights(graph):
    """
    Обчислює адаптивні вагові коефіцієнти показників центральності
    на основі гетерогенності степенів і модульності графа.
    """

    if graph.is_directed():
        raise ValueError("The graph must be undirected.")

    if graph.number_of_nodes() == 0:
        raise ValueError("The graph must contain at least one node.")

    # 1. Обчислення гетерогенності степенів вершин
    degrees = [degree for _, degree in graph.degree()]

    mean_degree = np.mean(degrees)
    mean_squared_degree = np.mean(np.array(degrees) ** 2)

    if mean_squared_degree == 0:
        H = 0.0
    else:
        H = 1 - (mean_degree ** 2 / mean_squared_degree)

    # Обмеження значення гетерогенності діапазоном [0; 1]
    H = max(0.0, min(H, 1.0))

    # 2. Визначення модульності графа за допомогою алгоритму Лувена
    if graph.number_of_edges() == 0:
        Q = 0.0
    else:
        communities = nx.community.louvain_communities(
            graph, seed=42
        )
        Q = nx.community.modularity(graph, communities)

    # Обмеження модульності для подальшого розрахунку ваг
    Q_positive = max(0.0, min(Q, 1.0))

    # 3. Формування початкових адаптивних вагових коефіцієнтів
    alpha = 0.20
    beta = 0.20
    gamma = 0.10

    raw_weights = {
        "degree": 0.25 + alpha * H,
        "eigenvector": 0.25 + (alpha / 2) * H,
        "betweenness": 0.25 + beta * Q_positive,
        "closeness": 0.25 + gamma * (
            1 - max(H, Q_positive)
        )
    }

    # 4. Нормалізація ваг для забезпечення їхньої суми, рівної 1
    total = sum(raw_weights.values())

    weights = {
        name: value / total
        for name, value in raw_weights.items()
    }

    return {
        "H": H,
        "Q": Q,
        "weights": weights
    }

# Формування набору малих реальних і синтетичних мереж
graphs = {
    # Реальні мережі, вбудовані в бібліотеку NetworkX
    "Karate Club": nx.karate_club_graph(),
    "Les Miserables": nx.les_miserables_graph(),

    # Генерація синтетичних мереж із фіксованим seed
    "Watts-Strogatz": nx.connected_watts_strogatz_graph(
        500, 6, 0.1, seed=42
    ),

    "Barabasi-Albert": nx.barabasi_albert_graph(
        1000, 3, seed=42
    )
}

# Адреси великих емпіричних мереж із репозиторію SNAP
snap_datasets = {
    "CA-GrQc": "https://snap.stanford.edu/data/ca-GrQc.txt.gz",
    "CA-HepTh": "https://snap.stanford.edu/data/ca-HepTh.txt.gz",
    "CA-AstroPh": "https://snap.stanford.edu/data/ca-AstroPh.txt.gz"
}

# Завантаження або повторне використання локально збережених наборів SNAP
for name, url in snap_datasets.items():

    file_path = DATA_DIR / f"{name}.txt.gz"

    if not file_path.exists():
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(url, file_path)
    else:
        print(f"Using existing dataset: {name}")

    # Побудова неорієнтованого графа з файлу ребер
    graph = nx.read_edgelist(
        str(file_path),
        comments="#",
        nodetype=int,
        create_using=nx.Graph()
    )

    graphs[name] = graph

    print(
        f"{name}: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} edges"
    )

def prepare_graph(graph):
    """
    Виконує попередню обробку графа перед аналізом:
    усуває петлі та залишає найбільшу компоненту зв'язності.
    """

    # Перетворення вхідного графа на простий неорієнтований граф
    graph = nx.Graph(graph)

    # Видалення петель
    graph.remove_edges_from(nx.selfloop_edges(graph))

    if graph.number_of_nodes() == 0:
        raise ValueError("The graph is empty.")

    # Виділення найбільшої компоненти зв'язності
    if not nx.is_connected(graph):
        largest_component = max(
            nx.connected_components(graph),
            key=len
        )
        graph = graph.subgraph(largest_component).copy()

    return graph

# Збір структурних характеристик графів до та після попередньої обробки
graph_info = []

for name, original_graph in graphs.items():

    graph = prepare_graph(original_graph)

    graph_info.append({
        "Graph": name,
        "Original nodes": original_graph.number_of_nodes(),
        "Original edges": original_graph.number_of_edges(),
        "Nodes for analysis": graph.number_of_nodes(),
        "Edges for analysis": graph.number_of_edges(),
        "Density": round(nx.density(graph), 5)
    })

# Формування та відображення таблиці характеристик мереж
graph_info_table = pd.DataFrame(graph_info)

display(graph_info_table)

def normalize_dict(values, nodes):
    """
    Нормалізує значення показника центральності методом Min-Max
    до діапазону [0; 1].
    """

    vals = np.array(
        [values[node] for node in nodes],
        dtype=float
    )

    vmin = vals.min()
    vmax = vals.max()

    # Якщо всі значення однакові, повертаються нулі
    if vmax == vmin:
        return {node: 0.0 for node in nodes}

    return {
        node: (values[node] - vmin) / (vmax - vmin)
        for node in nodes
    }

def analyze_graph(graph, graph_name):
    """
    Виконує комплексний аналіз графа:
    обчислює показники центральності, інтегральні оцінки,
    рейтинги вершин і результати порівняння.
    """

    # 1. Попередня обробка графа та визначення множини вершин
    G = prepare_graph(graph)
    nodes = list(G.nodes())

    # 2. Обчислення чотирьох показників центральності
    dc = nx.degree_centrality(G)

    # Для великих графів використовується наближене обчислення
    if G.number_of_nodes() > 2000:
        bc = nx.betweenness_centrality(
            G, k=500, seed=42
        )
    else:
        bc = nx.betweenness_centrality(G)

    cc = nx.closeness_centrality(G)

    ec = nx.eigenvector_centrality(
        G, max_iter=2000, tol=1e-06
    )

    # 3. Нормалізація показників центральності методом Min-Max
    dc_norm = normalize_dict(dc, nodes)
    bc_norm = normalize_dict(bc, nodes)
    cc_norm = normalize_dict(cc, nodes)
    ec_norm = normalize_dict(ec, nodes)

    # 4. Визначення адаптивних ваг на основі характеристик графа
    result = calculate_adaptive_weights(G)
    weights = result["weights"]

    # 5. Формування адаптивної та рівновагової інтегральних оцінок
    adaptive_scores = {}
    equal_scores = {}

    for node in nodes:

        # Інтегральна оцінка з адаптивними вагами
        adaptive_scores[node] = (
            weights["degree"] * dc_norm[node] +
            weights["betweenness"] * bc_norm[node] +
            weights["closeness"] * cc_norm[node] +
            weights["eigenvector"] * ec_norm[node]
        )

        # Контрольна оцінка з однаковими вагами показників
        equal_scores[node] = 0.25 * (
            dc_norm[node] +
            bc_norm[node] +
            cc_norm[node] +
            ec_norm[node]
        )

    # 6. Формування рейтингів Top-5 за окремими метриками та інтегральними оцінками
    top_k = min(5, len(nodes))

    ranking = {
        "Degree": sorted(
            nodes, key=lambda n: dc[n], reverse=True
        )[:top_k],

        "Betweenness": sorted(
            nodes, key=lambda n: bc[n], reverse=True
        )[:top_k],

        "Closeness": sorted(
            nodes, key=lambda n: cc[n], reverse=True
        )[:top_k],

        "Eigenvector": sorted(
            nodes, key=lambda n: ec[n], reverse=True
        )[:top_k],

        "Equal weights": sorted(
            nodes, key=lambda n: equal_scores[n], reverse=True
        )[:top_k],

        "Adaptive": sorted(
            nodes, key=lambda n: adaptive_scores[n], reverse=True
        )[:top_k]
    }

    # 7. Порівняння адаптивної оцінки з окремими показниками центральності
    metrics = {
        "Degree": dc,
        "Betweenness": bc,
        "Closeness": cc,
        "Eigenvector": ec
    }

    correlation_results = {}

    for name, metric in metrics.items():

        # Розрахунок рангових кореляцій Спірмена та Кендалла
        sp, _ = spearmanr(
            [adaptive_scores[n] for n in nodes],
            [metric[n] for n in nodes]
        )

        kt, _ = kendalltau(
            [adaptive_scores[n] for n in nodes],
            [metric[n] for n in nodes]
        )

        # Порівняння складу рейтингів Top-5 за коефіцієнтом Жаккара
        top_metric = set(ranking[name])
        top_adaptive = set(ranking["Adaptive"])

        intersection = len(top_metric & top_adaptive)
        union = len(top_metric | top_adaptive)

        jaccard = intersection / union if union else 0.0

        correlation_results[name] = {
            "Spearman": sp,
            "Kendall": kt,
            "Top overlap": intersection,
            "Jaccard": jaccard
        }

    # 8. Повернення результатів аналізу для подальшого порівняння
    return {
        "graph": G,
        "H": result["H"],
        "Q": result["Q"],
        "weights": weights,
        "ranking": ranking,
        "correlations": correlation_results,
        "adaptive_scores": adaptive_scores,
        "equal_scores": equal_scores
    }

# Проведення аналізу всіх семи мереж і збереження результатів
all_results = {}

for graph_name, graph in graphs.items():

    print(f"\nAnalyzing: {graph_name}")

    result = analyze_graph(graph, graph_name)

    all_results[graph_name] = result

    # Виведення структурних характеристик і вагових коефіцієнтів
    print("H:", round(result["H"], 4))
    print("Q:", round(result["Q"], 4))

    print("Adaptive weights:")

    for name, weight in result["weights"].items():
        print(f"  {name}: {weight:.4f}")

    # Виведення рейтингів за адаптивною та рівноваговою моделями
    print("Adaptive Top-5:", result["ranking"]["Adaptive"])
    print("Equal weights Top-5:", result["ranking"]["Equal weights"])

# Порівняння адаптивного Top-5 з рейтингами за окремими показниками центральності
difference_rows = []

for graph_name, result in all_results.items():

    adaptive_top = set(result["ranking"]["Adaptive"])

    for method in [
        "Degree",
        "Betweenness",
        "Closeness",
        "Eigenvector"
    ]:

        metric_top = set(result["ranking"][method])

        difference_rows.append({
            "Graph": graph_name,
            "Centrality": method,

            # Кількість спільних вершин у двох рейтингах
            "Common nodes": len(
                adaptive_top & metric_top
            ),

            # Подібність складу рейтингів за коефіцієнтом Жаккара
            "Jaccard": round(
                len(adaptive_top & metric_top) /
                len(adaptive_top | metric_top), 4
            ),

            # Вершини, наявні лише в одному з рейтингів
            "Only Adaptive": list(
                adaptive_top - metric_top
            ),

            "Only Centrality": list(
                metric_top - adaptive_top
            )
        })

difference_table = pd.DataFrame(difference_rows)

display(difference_table)

# Порівняння адаптивної та рівновагової інтегральних моделей
equal_adaptive_rows = []

for graph_name, result in all_results.items():

    adaptive_top = result["ranking"]["Adaptive"]
    equal_top = result["ranking"]["Equal weights"]

    adaptive_set = set(adaptive_top)
    equal_set = set(equal_top)

    # Підготовка значень оцінок усіх вершин для рангового порівняння
    nodes = list(result["graph"].nodes())

    adaptive_values = [
        result["adaptive_scores"][n]
        for n in nodes
    ]

    equal_values = [
        result["equal_scores"][n]
        for n in nodes
    ]

    # Обчислення кореляцій між двома інтегральними оцінками
    sp, _ = spearmanr(
        adaptive_values,
        equal_values
    )

    kt, _ = kendalltau(
        adaptive_values,
        equal_values
    )

    # Визначення позицій спільних вершин у рейтингах Top-5
    adaptive_positions = {
        node: i + 1
        for i, node in enumerate(adaptive_top)
    }

    equal_positions = {
        node: i + 1
        for i, node in enumerate(equal_top)
    }

    position_changes = {}

    for node in adaptive_set & equal_set:

        # Додатне значення означає підвищення позиції в адаптивному рейтингу
        position_changes[node] = (
            equal_positions[node] -
            adaptive_positions[node]
        )

    # Збереження результатів порівняння для поточного графа
    equal_adaptive_rows.append({

        "Graph": graph_name,

        "Common Top-5": len(
            adaptive_set & equal_set
        ),

        "Jaccard": round(
            len(adaptive_set & equal_set) /
            len(adaptive_set | equal_set), 4
        ),

        "Only Adaptive": list(
            adaptive_set - equal_set
        ),

        "Only Equal": list(
            equal_set - adaptive_set
        ),

        "Position changes": position_changes,

        "Spearman": round(sp, 4),

        "Kendall": round(kt, 4)
    })

equal_adaptive_table = pd.DataFrame(
    equal_adaptive_rows
)

display(equal_adaptive_table)

# Формування окремих матриць рейтингів Top-5 для кожної мережі
for graph_name, result in all_results.items():

    ranking_matrix = pd.DataFrame(
        result["ranking"]
    ).T

    ranking_matrix.columns = [
        "1 місце",
        "2 місце",
        "3 місце",
        "4 місце",
        "5 місце"
    ]

    print(f"\n=== {graph_name} ===")

    display(ranking_matrix)

# Формування зведеної таблиці рангових кореляцій і подібності Top-5
correlation_rows = []

for graph_name, result in all_results.items():

    for method, values in result["correlations"].items():

        correlation_rows.append({
            "Graph": graph_name,
            "Centrality": method,
            "Spearman": round(values["Spearman"], 4),
            "Kendall": round(values["Kendall"], 4),
            "Top-5 overlap": values["Top overlap"],
            "Jaccard": round(values["Jaccard"], 4)
        })

correlation_table = pd.DataFrame(correlation_rows)

display(correlation_table)

# Формування підсумкової таблиці структурних характеристик і адаптивних ваг
weight_rows = []

for graph_name, result in all_results.items():

    row = {
        "Graph": graph_name,
        "Nodes": result["graph"].number_of_nodes(),
        "Edges": result["graph"].number_of_edges(),
        "H": round(result["H"], 4),
        "Q": round(result["Q"], 4)
    }

    for name, weight in result["weights"].items():
        row[name] = round(weight, 4)

    weight_rows.append(row)

weights_table = pd.DataFrame(weight_rows)

display(weights_table)