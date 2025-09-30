import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, HeteroConv, SAGEConv
from torch_scatter import scatter_mean, scatter_max, scatter_add
from torch_geometric.data import HeteroData


class MultiViewHGNNLayer(nn.Module):
    """
    Multi-View Heterogeneous Graph Neural Network Layer.

    This layer implements the node-to-hyperedge and hyperedge-to-node message passing
    mechanism to fuse topological and geometric information.

    Args:
        hidden_dim (int): Dimension of hidden features
        num_heads (int): Number of attention heads
        dropout (float): Dropout rate
    """

    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super(MultiViewHGNNLayer, self).__init__()

        self.hidden_dim = hidden_dim

        # Node-to-hyperedge transformations (Equation 8)
        self.cell_to_net = nn.Linear(hidden_dim, hidden_dim)
        self.grid_to_net = nn.Linear(hidden_dim, hidden_dim)

        # Net fusion transformation (Equation 9)
        self.net_fusion = nn.Linear(hidden_dim * 2, hidden_dim)

        # Hyperedge-to-node transformations
        self.cell_hyperedge_agg = nn.Linear(hidden_dim, hidden_dim)
        self.net_to_cell_agg = nn.Linear(hidden_dim, hidden_dim)
        self.grid_hyperedge_agg = nn.Linear(hidden_dim, hidden_dim)
        self.net_to_grid_agg = nn.Linear(hidden_dim, hidden_dim)

        # Grid spatial aggregation using attention
        self.grid_spatial_agg = GATConv(
            hidden_dim,
            hidden_dim // num_heads,
            heads=num_heads,
            dropout=dropout,
            concat=True
        )

        # Final fusion transformations (Equations 11-12)
        self.cell_fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        self.grid_fusion = nn.Linear(hidden_dim * 2, hidden_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, cell_hypergraph, grid_hypergraph):
        """
        Forward pass of the Multi-View HGNN Layer.

        Args:
            cell_hypergraph (HeteroData): Cell-based hypergraph
            grid_hypergraph (HeteroData): Grid-based hypergraph

        Returns:
            tuple: Updated cell-based and grid-based hypergraphs
        """
        updated_cell_hypergraph = HeteroData()
        updated_grid_hypergraph = HeteroData()

        # Copy edge structure
        for edge_type in cell_hypergraph.edge_types:
            updated_cell_hypergraph[edge_type].edge_index = cell_hypergraph[edge_type].edge_index.clone()

        for edge_type in grid_hypergraph.edge_types:
            updated_grid_hypergraph[edge_type].edge_index = grid_hypergraph[edge_type].edge_index.clone()

        # Step 1: Node-to-hyperedge message passing (Equation 8)
        cell_to_net_embeddings = self._node_to_hyperedge(
            cell_hypergraph, 'cell', 'net', ('cell', 'to', 'net'), self.cell_to_net
        )

        grid_to_net_embeddings = self._node_to_hyperedge(
            grid_hypergraph, 'grid', 'net', ('grid', 'to', 'net'), self.grid_to_net
        )

        # Step 2: Fuse net embeddings from both views (Equation 9)
        num_nets = min(cell_to_net_embeddings.size(0), grid_to_net_embeddings.size(0))
        cell_to_net_embeddings = cell_to_net_embeddings[:num_nets]
        grid_to_net_embeddings = grid_to_net_embeddings[:num_nets]

        fused_net_embeddings = torch.cat([cell_to_net_embeddings, grid_to_net_embeddings], dim=1)
        fused_net_embeddings = self.net_fusion(fused_net_embeddings)
        fused_net_embeddings = F.relu(fused_net_embeddings)
        fused_net_embeddings = self.dropout(fused_net_embeddings)

        # Step 3: Hyperedge-to-node message passing
        # For cell nodes (Equations 10-11)
        net_to_cell_embeddings = self._hyperedge_to_node(
            cell_hypergraph, 'net', 'cell', ('net', 'to', 'cell'),
            fused_net_embeddings, self.net_to_cell_agg
        )

        cell_hyperedge_embeddings = self._hyperedge_through_path(
            cell_hypergraph, 'cell', 'net', 'cell',
            ('cell', 'to', 'net'), ('net', 'to', 'cell'),
            cell_hypergraph['cell'].h, self.cell_hyperedge_agg
        )

        # Fuse cell embeddings
        cell_embeddings = torch.cat([net_to_cell_embeddings, cell_hyperedge_embeddings], dim=1)
        cell_embeddings = self.cell_fusion(cell_embeddings)
        cell_embeddings = F.relu(cell_embeddings)
        cell_embeddings = self.dropout(cell_embeddings)

        # For grid nodes (Equation 12)
        net_to_grid_embeddings = self._hyperedge_to_node(
            grid_hypergraph, 'net', 'grid', ('net', 'to', 'grid'),
            fused_net_embeddings, self.net_to_grid_agg
        )

        # Process grid spatial messages
        if ('grid', 'adjacent', 'grid') in grid_hypergraph.edge_types:
            grid_features = grid_hypergraph['grid'].h
            grid_edge_index = grid_hypergraph[('grid', 'adjacent', 'grid')].edge_index
            grid_spatial_embeddings = self.grid_spatial_agg(grid_features, grid_edge_index)
        else:
            grid_spatial_embeddings = grid_hypergraph['grid'].h

        # Fuse grid embeddings
        grid_embeddings = torch.cat([net_to_grid_embeddings, grid_spatial_embeddings], dim=1)
        grid_embeddings = self.grid_fusion(grid_embeddings)
        grid_embeddings = F.relu(grid_embeddings)
        grid_embeddings = self.dropout(grid_embeddings)

        # Update node embeddings
        updated_cell_hypergraph['cell'].h = cell_embeddings
        updated_cell_hypergraph['net'].h = fused_net_embeddings

        updated_grid_hypergraph['grid'].h = grid_embeddings
        updated_grid_hypergraph['net'].h = fused_net_embeddings

        return updated_cell_hypergraph, updated_grid_hypergraph

    def _node_to_hyperedge(self, hypergraph, src_type, dst_type, edge_type, transform_fn):
        """
        Perform node-to-hyperedge message passing.
        """
        if edge_type in hypergraph.edge_types:
            edge_index = hypergraph[edge_type].edge_index
            src_embeddings = hypergraph[src_type].h
            src_embeddings = transform_fn(src_embeddings)

            src_nodes = edge_index[0]
            dst_nodes = edge_index[1]
            src_node_embeddings = src_embeddings[src_nodes]

            dst_embeddings = scatter_mean(
                src_node_embeddings, dst_nodes, dim=0,
                dim_size=hypergraph[dst_type].num_nodes
            )

            return dst_embeddings
        else:
            return torch.zeros(
                hypergraph[dst_type].num_nodes, self.hidden_dim,
                device=hypergraph[src_type].h.device
            )

    def _hyperedge_to_node(self, hypergraph, src_type, dst_type, edge_type,
                           src_embeddings, transform_fn):
        """
        Perform hyperedge-to-node message passing.
        """
        if edge_type in hypergraph.edge_types:
            edge_index = hypergraph[edge_type].edge_index
            transformed_embeddings = transform_fn(src_embeddings)

            src_nodes = edge_index[0]
            dst_nodes = edge_index[1]
            src_node_embeddings = transformed_embeddings[src_nodes]

            dst_embeddings = scatter_mean(
                src_node_embeddings, dst_nodes, dim=0,
                dim_size=hypergraph[dst_type].num_nodes
            )

            return dst_embeddings
        else:
            return torch.zeros(
                hypergraph[dst_type].num_nodes, self.hidden_dim,
                device=src_embeddings.device
            )

    def _hyperedge_through_path(self, hypergraph, src_type, mid_type, dst_type,
                                src_to_mid_edge_type, mid_to_dst_edge_type,
                                src_embeddings, transform_fn):
        """
        Perform node-to-node message passing through hyperedges (two-hop path).
        """
        if (src_to_mid_edge_type in hypergraph.edge_types and
                mid_to_dst_edge_type in hypergraph.edge_types):

            src_to_mid_edge_index = hypergraph[src_to_mid_edge_type].edge_index
            mid_to_dst_edge_index = hypergraph[mid_to_dst_edge_type].edge_index

            transformed_embeddings = transform_fn(src_embeddings)

            # First hop: src to mid
            src_nodes_1 = src_to_mid_edge_index[0]
            mid_nodes_1 = src_to_mid_edge_index[1]
            src_node_embeddings = transformed_embeddings[src_nodes_1]

            mid_embeddings = scatter_mean(
                src_node_embeddings, mid_nodes_1, dim=0,
                dim_size=hypergraph[mid_type].num_nodes
            )

            # Second hop: mid to dst
            mid_nodes_2 = mid_to_dst_edge_index[0]
            dst_nodes_2 = mid_to_dst_edge_index[1]
            mid_node_embeddings = mid_embeddings[mid_nodes_2]

            dst_embeddings = scatter_mean(
                mid_node_embeddings, dst_nodes_2, dim=0,
                dim_size=hypergraph[dst_type].num_nodes
            )

            return dst_embeddings
        else:
            return torch.zeros(
                hypergraph[dst_type].num_nodes, self.hidden_dim,
                device=src_embeddings.device
            )


class MultiViewHGNN(nn.Module):
    """
    Multi-View Heterogeneous Graph Neural Network for MIHC.

    Args:
        hidden_dim (int): Dimension of hidden features
        num_layers (int): Number of HGNN layers
        num_heads (int): Number of attention heads
        dropout (float): Dropout rate
    """

    def __init__(self, hidden_dim, num_layers=4, num_heads=4, dropout=0.1):
        super(MultiViewHGNN, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.mv_hgnn_layers = nn.ModuleList([
            MultiViewHGNNLayer(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Subgraph readout for contrastive learning
        self.cell_subgraph_readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.grid_subgraph_readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, cell_hypergraph, grid_hypergraph,
                cell_bottleneck=None, grid_bottleneck=None):
        """
        Forward pass of the Multi-View HGNN.

        Args:
            cell_hypergraph (HeteroData): Cell-based hypergraph
            grid_hypergraph (HeteroData): Grid-based hypergraph
            cell_bottleneck (HeteroData, optional): Cell-based bottleneck subgraph
            grid_bottleneck (HeteroData, optional): Grid-based bottleneck subgraph

        Returns:
            tuple: Updated hypergraphs and subgraph embeddings
        """
        # Apply Multi-View HGNN layers
        for layer in self.mv_hgnn_layers:
            cell_hypergraph, grid_hypergraph = layer(cell_hypergraph, grid_hypergraph)

        # Generate subgraph embeddings for contrastive learning (Equation 13)
        if cell_bottleneck is not None and grid_bottleneck is not None:
            cell_subgraph_embedding = self._generate_subgraph_embedding(
                cell_hypergraph, 'cell', cell_bottleneck, self.cell_subgraph_readout
            )

            grid_subgraph_embedding = self._generate_subgraph_embedding(
                grid_hypergraph, 'grid', grid_bottleneck, self.grid_subgraph_readout
            )
        else:
            cell_subgraph_embedding = None
            grid_subgraph_embedding = None

        return cell_hypergraph, grid_hypergraph, cell_subgraph_embedding, grid_subgraph_embedding

    def _generate_subgraph_embedding(self, hypergraph, node_type, bottleneck, readout_fn):
        """
        Generate subgraph embedding for contrastive learning.

        Following paper Equation 13: h_S = Aggregate({h_v' | v ∈ V_S})
        Uses threshold-based selection instead of soft weighting.

        Args:
            hypergraph (HeteroData): Input hypergraph
            node_type (str): Node type ('cell' or 'grid')
            bottleneck (HeteroData): Bottleneck subgraph
            readout_fn (nn.Module): Readout function

        Returns:
            torch.Tensor: Subgraph embedding [batch_size, hidden_dim]
        """
        node_embeddings = hypergraph[node_type].h
        node_probs = bottleneck[node_type].prob

        # Check if we have batch information
        if hasattr(hypergraph[node_type], 'batch'):
            batch = hypergraph[node_type].batch
            batch_size = int(batch.max().item()) + 1

            # Generate one embedding per graph in batch
            subgraph_embeddings = []
            threshold = 0.5  # Following paper's suggestion for bottleneck selection

            for i in range(batch_size):
                # Get nodes in this batch
                mask = batch == i
                embs = node_embeddings[mask]
                probs = node_probs[mask]

                # Select bottleneck nodes (high probability nodes)
                bottleneck_mask = probs > threshold

                if bottleneck_mask.sum() > 0:
                    # Use only bottleneck nodes
                    bottleneck_embs = embs[bottleneck_mask]
                    subgraph_emb = bottleneck_embs.mean(dim=0)
                else:
                    # Fallback: use all nodes with probability weighting
                    weighted_embs = embs * probs.unsqueeze(1)
                    subgraph_emb = weighted_embs.sum(dim=0) / (probs.sum() + 1e-8)

                subgraph_embeddings.append(subgraph_emb)

            subgraph_embeddings = torch.stack(subgraph_embeddings)
        else:
            # No batch info, treat as single graph
            threshold = 0.5
            bottleneck_mask = node_probs > threshold

            if bottleneck_mask.sum() > 0:
                bottleneck_embs = node_embeddings[bottleneck_mask]
                subgraph_embeddings = bottleneck_embs.mean(dim=0, keepdim=True)
            else:
                # Fallback
                weighted_embeddings = node_embeddings * node_probs.unsqueeze(1)
                subgraph_embeddings = (weighted_embeddings.sum(dim=0) /
                                       (node_probs.sum() + 1e-8)).unsqueeze(0)

        # Apply readout function
        subgraph_embeddings = readout_fn(subgraph_embeddings)

        return subgraph_embeddings