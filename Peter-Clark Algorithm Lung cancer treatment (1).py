#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv("Cleaned_Lung_Cancer_dataset(1).csv")
df = df.drop('Days from Diagnosis to Treatment', axis=1)
df = df[(df['Cancer Cell Type'] != 'Not Lung Cancer') &
        (df['Cause of Death'] != 'Not Applicable') & 
        (df['Cause of Death'] != 'Unknown')]
df = df.reset_index(drop=True)

n_synth = 1000
synth_df = pd.DataFrame({col: np.random.choice(df[col].dropna(), size=n_synth, replace=True) for col in df.columns})

# Display sample rows
print(df.head())
df


# In[2]:


from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
from causallearn.search.ConstraintBased.PC import pc
from causallearn.graph.GraphNode import GraphNode

# 1. Initialize the knowledge object
kn = BackgroundKnowledge()

# 2. Re-run PC briefly to get the nodes, OR define nodes manually
# The easiest way is to get the list of nodes from your dataset headers
nodes = [GraphNode(col) for col in df.columns]
node_map = {col: nodes[i] for i, col in enumerate(df.columns)}

# 3. Forbid 'Cause of Death' from causing anything
death_node = node_map['Cause of Death']
for col_name, target_node in node_map.items():
    if col_name != 'Cause of Death':
        kn.add_forbidden_by_node(death_node, target_node)

# 4. Forbid treatment from causing biological traits
treat_node = node_map['Treatment Plan']
kn.add_forbidden_by_node(treat_node, node_map['Cancer Cell Type'])
kn.add_forbidden_by_node(treat_node, node_map['Metastatic Spread'])

# 5. Force known clinical paths
kn.add_required_by_node(node_map['Metastatic Spread'], treat_node)
kn.add_required_by_node(treat_node, death_node)

# 6. Re-run PC with this knowledge
cg_refined = pc(df.to_numpy(), alpha=0.05, indep_test='chisq', knowledge=kn)

# 7. Success check
print("Refined Graph edges:")
print(cg_refined.G)
  


# In[3]:


# Create a dictionary to map X indices to your actual column names
labels = {f'X{i+1}': col for i, col in enumerate(df.columns)}

print("Refined Causal Relationships Found:")
# Use the refined graph object
for edge in cg_refined.G.get_graph_edges():
    # Get the names (X1, X2, etc.) and map them to column names
    n1_name = edge.get_node1().get_name()
    n2_name = edge.get_node2().get_name()
    
    node1 = labels.get(n1_name, n1_name)
    node2 = labels.get(n2_name, n2_name)

    # Determine direction
    if edge.get_numerical_endpoint1() == -1 and edge.get_numerical_endpoint2() == 1:
        arrow = "-->"
    elif edge.get_numerical_endpoint1() == 1 and edge.get_numerical_endpoint2() == 1:
        arrow = "<->"
    else:
        arrow = "---"
        
    print(f"{node1} {arrow} {node2}")


# In[4]:


import networkx as nx
import matplotlib.pyplot as plt

# 1. Get the adjacency matrix from your REFINED result
# Changed 'cg' to 'cg_refined' to match your previous cell
adj = cg_refined.G.graph 

# 2. Create a NetworkX graph
G = nx.DiGraph()

# Add nodes with Labels
nodes = df.columns.tolist()
G.add_nodes_from(nodes)

# 3. Add edges based on the PC algorithm results
# 1 indicates a directed edge (-->), -1 indicates an undirected edge (---)
for i in range(len(nodes)):
    for j in range(len(nodes)):
        if adj[i, j] == 1 and adj[j, i] == -1:
            G.add_edge(nodes[i], nodes[j])
        elif adj[i, j] == -1 and adj[j, i] == -1:
            # Undirected edge represented without an arrow for visualization
            G.add_edge(nodes[i], nodes[j], arrowhead='none')

# 4. Draw the graph
plt.figure(figsize=(14, 10))
pos = nx.spring_layout(G, seed=42, k=2)  # Increased k for better node spacing
nx.draw(G, pos, with_labels=True, node_color='skyblue', 
        node_size=4000, edge_color='gray', font_size=9, 
        font_weight='bold', arrowsize=20)

plt.title("Refined Causal Discovery Results (PC Algorithm)")
plt.show()


# In[5]:


from causallearn.search.ScoreBased.GES import ges

# 1. Prepare data
X = df.to_numpy()

# 2. Execute GES with knowledge passed via parameters
# Some versions of GES require knowledge to be inside a dictionary
Record = ges(X, score_func='local_score_BIC', node_names=df.columns.tolist(), parameters={'knowledge': kn})

# 3. Store the result
cg_ges = Record['G']

print("GES Causal Discovery Complete.")
print(cg_ges)


# In[ ]:





# In[ ]:




