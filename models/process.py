import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_scatter import scatter_mean


class ProcessModule(nn.Module):
    """
    Process Module for MIHC.

    This module processes raw multi-view data, including cell-based netlist and
    grid-based layout, into hypergraphs with shared net features as the bridge
    between the two views.

    Args:
        cell_feature_dim (int): Dimension of cell node features
        grid_feature_dim (int): Dimension of grid node features
        hidden_dim (int): Dimension of hidden features
    """

    def __init__(self, cell_feature_dim, grid_feature_dim, hidden_dim):
        super(ProcessModule, self).__init__()

        # Cell feature transformation
        self.cell_feature_transform = nn.Sequential(
            nn.Linear(cell_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Grid feature transformation
        self.grid_feature_transform = nn.Sequential(
            nn.Linear(grid_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Net feature aggregation from cell view
        self.cell_to_net_agg = nn.Linear(hidden_dim, hidden_dim)

        # Net feature aggregation from grid view
        self.grid_to_net_agg = nn.Linear(hidden_dim, hidden_dim)

        # Net fusion transformation (Equation 9 in paper)
        self.net_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )

        self.hidden_dim = hidden_dim

    def forward(self, cell_hypergraph, grid_hypergraph):
        """
        Forward pass of the Process Module.

        Args:
            cell_hypergraph (HeteroData): Cell-based hypergraph
            grid_hypergraph (HeteroData): Grid-based hypergraph

        Returns:
            tuple: Processed cell-based and grid-based hypergraphs with shared net features
        """
        # Process cell node features
        cell_features = cell_hypergraph['cell'].x
        cell_features = self.cell_feature_transform(cell_features)
        cell_hypergraph['cell'].h = cell_features

        # Process grid node features
        grid_features = grid_hypergraph['grid'].x
        grid_features = self.grid_feature_transform(grid_features)
        grid_hypergraph['grid'].h = grid_features

        # Determine number of nets (should be the same in both views)
        num_nets_cell = cell_hypergraph['net'].num_nodes if 'net' in cell_hypergraph.node_types else 0
        num_nets_grid = grid_hypergraph['net'].num_nodes if 'net' in grid_hypergraph.node_types else 0
        num_nets = max(num_nets_cell, num_nets_grid)

        # Initialize net features from cell view (Equation 8)
        cell_net_features = self._aggregate_to_nets(
            cell_hypergraph,
            'cell',
            'net',
            ('cell', 'to', 'net'),
            cell_features,
            self.cell_to_net_agg,
            num_nets
        )

        # Initialize net features from grid view (Equation 8)
        grid_net_features = self._aggregate_to_nets(
            grid_hypergraph,
            'grid',
            'net',
            ('grid', 'to', 'net'),
            grid_features,
            self.grid_to_net_agg,
            num_nets
        )

        # Fuse net features from both views (Equation 9)
        # This is the key "net-based bridging" mechanism
        fused_net_features = torch.cat([cell_net_features, grid_net_features], dim=1)
        fused_net_features = self.net_fusion(fused_net_features)

        # Assign the SAME fused net features to both hypergraphs
        # This creates the bridge between cell and grid views
        cell_hypergraph['net'].h = fused_net_features
        grid_hypergraph['net'].h = fused_net_features

        return cell_hypergraph, grid_hypergraph

    def _aggregate_to_nets(self, hypergraph, src_type, dst_type, edge_type,
                           src_features, transform_fn, num_nets):
        """
        Aggregate node features to net features through message passing.

        Args:
            hypergraph (HeteroData): Input hypergraph
            src_type (str): Source node type
            dst_type (str): Destination node type
            edge_type (tuple): Edge type
            src_features (torch.Tensor): Source node features
            transform_fn (nn.Module): Transformation function
            num_nets (int): Number of nets

        Returns:
            torch.Tensor: Aggregated net features
        """
        if edge_type in hypergraph.edge_types:
            edge_index = hypergraph[edge_type].edge_index

            # Apply transformation to source features
            transformed_features = transform_fn(src_features)

            # Message passing from source to destination
            src_nodes = edge_index[0]
            dst_nodes = edge_index[1]
            src_node_features = transformed_features[src_nodes]

            # Aggregate using mean
            net_features = scatter_mean(
                src_node_features,
                dst_nodes,
                dim=0,
                dim_size=num_nets
            )

            return net_features
        else:
            # If no edges exist, return zeros
            return torch.zeros(num_nets, self.hidden_dim, device=src_features.device)