import networkx as nx
import matplotlib.pyplot as plt
import causallearn

G = nx.DiGraph()

G.add_edges_from([
    ("Age", "Neurodegeneration"),
    ("Neurodegeneration", "Sleep disturbances"),
    ("Neurodegeneration", "Motor decline"),
    ("Motor decline", "PD conversion")
])

pos = nx.spring_layout(G, seed=42, k=2)

nx.draw(G, pos, with_labels=True, node_size=3500,
        node_color="lightblue", arrows=True, font_size=9)
print(nx.is_directed_acyclic_graph(G))

print(list(nx.all_simple_paths(G, "Age", "PD conversion")))

plt.show()
