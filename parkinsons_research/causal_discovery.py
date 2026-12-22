import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import webbrowser
from pathlib import Path
from matplotlib.lines import Line2D
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.GraphUtils import GraphUtils


# Load dataset
df = pd.read_csv(Path(__file__).resolve().parent / "pd_dataset.csv")

# Extract baseline observations
baseline_df = df[df["YEAR"] == 0].copy()

# Select numerical variables
numeric_df = baseline_df.select_dtypes(include="number")

# Automatically filter variables
eligible_variables = numeric_df.columns[
    (numeric_df.isna().mean() <= 0.20) &
    (numeric_df.nunique() >= 10)
]

model_df = numeric_df[eligible_variables].drop(
    columns=["PATNO", "SITE", "PRIMDIAG"]
)

# Remove missing observations
model_df = model_df.dropna()

# Identify redundant variables
correlation_matrix = model_df.corr()

redundant_variables = []

for variable1 in model_df.columns:
    for variable2 in model_df.columns:
        if variable1 != variable2:
            if variable1 not in redundant_variables:
                if variable2 not in redundant_variables:
                    correlation = correlation_matrix.loc[variable1, variable2]

                    if abs(correlation) > 0.99:
                        redundant_variables.append(variable2)

model_df = model_df.drop(columns=redundant_variables)

print("Removed variables:", redundant_variables)
print("Final dataset shape:", model_df.shape)


# Prepare data for causal discovery
node_names = model_df.columns.tolist()
data = model_df.to_numpy()

# Run PC algorithm
cg = pc(
    data,
    alpha=0.05,
    indep_test="fisherz",
    stable=True,
    node_names=node_names,
    show_progress=False
)

print(cg.G)


# Convert to NetworkX graph
cg.to_nx_graph()
G = cg.nx_graph

# Automatically identify communities
communities = list(
    nx.community.greedy_modularity_communities(
        G.to_undirected()
    )
)

print("Number of communities:", len(communities))


# Assign descriptive community titles
community_titles = {
    1: "Age, Cognition and Memory",
    2: "Sleep, Autonomic Function and Olfaction",
    3: "Motor Function, Medication and Cognition",
    4: "Putamen and Striatum Imaging",
    5: "Education and Cognitive Performance",
    6: "Depression and Motor Function",
    7: "Anxiety Measurements",
    8: "Caudate Imaging"
}


# Identify which community each variable belongs to
node_community = {}

for i, community in enumerate(communities):
    for node in community:
        node_community[node] = i + 1


# Store discovered relationships
directed_edges = cg.find_fully_directed()
undirected_edges = cg.find_undirected()


# Identify cross-community relationships
cross_community_edges = []

for source, target in directed_edges:
    if node_community[source] != node_community[target]:
        cross_community_edges.append(
            (source, target, "directed")
        )

for source, target in undirected_edges:
    if node_community[source] != node_community[target]:

        # Avoid counting undirected edges twice
        if source < target:
            cross_community_edges.append(
                (source, target, "undirected")
            )

print("\nCross-community relationships:",
      len(cross_community_edges))


# Build overall community network
community_graph = nx.Graph()

for i in range(1, len(communities) + 1):
    community_graph.add_node(i)

for source, target, relationship in cross_community_edges:

    community1 = node_community[source]
    community2 = node_community[target]

    if community_graph.has_edge(community1, community2):
        community_graph[community1][community2]["weight"] += 1
    else:
        community_graph.add_edge(
            community1, community2, weight=1
        )


# Create one vertical figure
number_of_sections = len(communities) + 2

fig, axes = plt.subplots(
    number_of_sections, 1,
    figsize=(16, 9 * number_of_sections),
    squeeze=False
)


# -----------------------------------------
# SECTION 1: OVERALL COMMUNITY NETWORK
# -----------------------------------------

ax = axes[0, 0]

community_pos = nx.kamada_kawai_layout(community_graph)

nx.draw_networkx_nodes(
    community_graph,
    community_pos,
    node_size=2500,
    node_color="lightblue",
    ax=ax
)

# Label each community
community_labels = {}

for node in community_graph.nodes:
    community_labels[node] = f"Community {node}"

nx.draw_networkx_labels(
    community_graph,
    community_pos,
    labels=community_labels,
    font_size=10,
    ax=ax
)

# Draw connections between communities
for community1, community2 in community_graph.edges:

    weight = community_graph[community1][community2]["weight"]

    nx.draw_networkx_edges(
        community_graph,
        community_pos,
        edgelist=[(community1, community2)],
        width=1 + weight * 0.5,
        edge_color="gray",
        ax=ax
    )

# Display number of connections
edge_labels = nx.get_edge_attributes(
    community_graph, "weight"
)

nx.draw_networkx_edge_labels(
    community_graph,
    community_pos,
    edge_labels=edge_labels,
    font_size=12,
    ax=ax
)

ax.set_title(
    "Overall Community Network\n"
    "Numbers represent connections between communities",
    fontsize=18,
    pad=25
)

ax.set_aspect("equal")
ax.margins(0.25)
ax.axis("off")


# -----------------------------------------
# SECTION 2: INDIVIDUAL COMMUNITY GRAPHS
# -----------------------------------------

for i, community in enumerate(communities):

    ax = axes[i + 1, 0]
    subgraph = G.subgraph(community)

    title = community_titles.get(i + 1, "Unclassified")

    print(f"\nCommunity {i + 1}: {title}")

    for node in community:
        print(node_names[node])

    # Calculate node positions
    pos = nx.kamada_kawai_layout(
        subgraph.to_undirected()
    )

    # Draw nodes
    nx.draw_networkx_nodes(
        subgraph, pos,
        node_size=900,
        node_color="lightblue",
        ax=ax
    )

    # Position labels above nodes
    label_pos = {}

    for node in pos:
        x, y = pos[node]
        label_pos[node] = (x, y + 0.08)

    # Draw variable names
    nx.draw_networkx_labels(
        subgraph, label_pos,
        labels={node: node_names[node] for node in community},
        font_size=10,
        ax=ax
    )

    # Draw directed relationships
    for source, target in directed_edges:

        if source in community and target in community:

            nx.draw_networkx_edges(
                subgraph, pos,
                edgelist=[(source, target)],
                edge_color="blue",
                arrows=True,
                arrowsize=20,
                node_size=900,
                ax=ax
            )

    # Draw undirected relationships
    for source, target in undirected_edges:

        if source in community and target in community:

            nx.draw_networkx_edges(
                subgraph, pos,
                edgelist=[(source, target)],
                edge_color="green",
                arrows=False,
                ax=ax
            )

    # Add descriptive community title
    ax.set_title(
        f"Community {i + 1}: {title}\n"
        f"({len(community)} Variables)",
        fontsize=18,
        pad=25
    )

    ax.set_aspect("equal")
    ax.margins(0.25)
    ax.axis("off")


# -----------------------------------------
# SECTION 3: CROSS-COMMUNITY RELATIONSHIPS
# -----------------------------------------

ax = axes[-1, 0]

ax.set_title(
    "Cross-Community Relationships",
    fontsize=18,
    pad=25
)

ax.axis("off")

# Group relationships by community pair
cross_groups = {}

for source, target, relationship in cross_community_edges:

    community1 = node_community[source]
    community2 = node_community[target]

    pair = tuple(sorted([community1, community2]))

    if pair not in cross_groups:
        cross_groups[pair] = []

    if relationship == "directed":
        symbol = "->"
    else:
        symbol = "—"

    text = (
        f"{node_names[source]} (C{community1}) "
        f"{symbol} "
        f"{node_names[target]} (C{community2})"
    )

    cross_groups[pair].append(text)


# Create readable list of relationships
relationship_text = ""

for pair in sorted(cross_groups):

    community1, community2 = pair

    relationship_text += (
        f"Community {community1} and Community {community2}\n"
    )

    for relationship in cross_groups[pair]:
        relationship_text += f"    {relationship}\n"

    relationship_text += "\n"

if not cross_groups:
    relationship_text = "No cross-community relationships found."

ax.text(
    0.05, 0.98,
    relationship_text,
    transform=ax.transAxes,
    fontsize=12,
    verticalalignment="top"
)

print("\nCross-Community Relationships:\n")
print(relationship_text)


# -----------------------------------------
# LEGEND AND FINAL FORMATTING
# -----------------------------------------

legend_elements = [
    Line2D(
        [0], [0],
        color="blue",
        marker=">",
        markevery=[1],
        label="Directed relationship"
    ),
    Line2D(
        [0], [0],
        color="green",
        label="Undirected relationship"
    ),
    Line2D(
        [0], [0],
        color="gray",
        linewidth=3,
        label="Cross-community connectivity"
    )
]

# Add legend to overall community network
axes[0, 0].legend(
    handles=legend_elements,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.05),
    ncol=3,
    fontsize=11
)

# Main title
fig.suptitle(
    "Parkinson's Disease - PC Causal Discovery",
    fontsize=24,
    y=0.995
)

plt.tight_layout(
    rect=[0, 0, 1, 0.985],
    h_pad=5
)

# Save as PDF
output_path = (
    Path(__file__).resolve().parent /
    "causal_communities.pdf"
)

plt.savefig(output_path, bbox_inches="tight")

print("\nGraph saved to:", output_path)

plt.close()

# Automatically open PDF
webbrowser.open(output_path.as_uri())