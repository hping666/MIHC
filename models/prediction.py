import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData


class PredictionModule(nn.Module):
    """
    Prediction Module for MIHC.

    This module maps node embeddings to congestion predictions in both cell-based
    and grid-based views.

    Args:
        hidden_dim (int): Dimension of hidden features
        dropout (float): Dropout rate
    """

    def __init__(self, hidden_dim, dropout=0.1):
        super(PredictionModule, self).__init__()

        # MLP for cell-based congestion prediction
        self.cell_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        # MLP for grid-based congestion prediction
        self.grid_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, cell_hypergraph, grid_hypergraph):
        """
        Forward pass of the Prediction Module.

        Args:
            cell_hypergraph (HeteroData): Cell-based hypergraph
            grid_hypergraph (HeteroData): Grid-based hypergraph

        Returns:
            tuple: Cell-based and grid-based congestion predictions
        """
        cell_embeddings = cell_hypergraph['cell'].h
        grid_embeddings = grid_hypergraph['grid'].h

        cell_congestion = self.cell_predictor(cell_embeddings).squeeze(-1)
        grid_congestion = self.grid_predictor(grid_embeddings).squeeze(-1)

        # Apply non-negative constraint (congestion is always non-negative)
        cell_congestion = F.relu(cell_congestion)
        grid_congestion = F.relu(grid_congestion)

        return cell_congestion, grid_congestion


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for aligning cell-based and grid-based subgraph embeddings.

    Following paper Equation 14.

    Args:
        temperature (float): Temperature parameter
    """

    def __init__(self, temperature=0.07):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, cell_embeddings, grid_embeddings):
        """
        Forward pass of the Contrastive Loss.

        Args:
            cell_embeddings (torch.Tensor): Cell-based subgraph embeddings [batch_size, hidden_dim]
            grid_embeddings (torch.Tensor): Grid-based subgraph embeddings [batch_size, hidden_dim]

        Returns:
            torch.Tensor: Contrastive loss
        """
        # Normalize embeddings
        cell_embeddings = F.normalize(cell_embeddings, dim=1)
        grid_embeddings = F.normalize(grid_embeddings, dim=1)

        # Compute similarity matrix
        batch_size = cell_embeddings.size(0)
        similarity_matrix = torch.matmul(cell_embeddings, grid_embeddings.T) / self.temperature

        # Labels: positive pairs are on the diagonal
        labels = torch.arange(batch_size, device=similarity_matrix.device)

        # Compute bidirectional loss
        loss_cell_to_grid = F.cross_entropy(similarity_matrix, labels)
        loss_grid_to_cell = F.cross_entropy(similarity_matrix.T, labels)

        # Average bidirectional loss
        loss = (loss_cell_to_grid + loss_grid_to_cell) / 2

        return loss


class InformationBottleneckLoss(nn.Module):
    """
    Information Bottleneck Loss for subgraph extraction.

    Following paper Equation 7:
    L_MVIB = -I(H_S^C; H_S^G) + β·D_SKL(p_θ(H_S^C|H^C) || p_γ(H_S^G|H^G))

    The first term maximizes mutual information between cell and grid subgraph structures.
    The second term regularizes the bottleneck probability distributions.

    Args:
        beta (float): Trade-off parameter between compression and relevant information
    """

    def __init__(self, beta=0.1):
        super(InformationBottleneckLoss, self).__init__()
        self.beta = beta

    def forward(self, cell_probs, grid_probs, cell_subgraph_emb, grid_subgraph_emb):
        """
        Forward pass of the Information Bottleneck Loss.

        Args:
            cell_probs (torch.Tensor): Cell node probabilities
            grid_probs (torch.Tensor): Grid node probabilities
            cell_subgraph_emb (torch.Tensor): Cell subgraph embeddings [batch_size, hidden_dim]
            grid_subgraph_emb (torch.Tensor): Grid subgraph embeddings [batch_size, hidden_dim]

        Returns:
            torch.Tensor: Information bottleneck loss
        """
        # First term: Mutual information between subgraph embeddings
        # We want to MAXIMIZE this, so we use negative
        if cell_subgraph_emb is not None and grid_subgraph_emb is not None:
            mutual_info = self._estimate_mutual_information(
                cell_subgraph_emb, grid_subgraph_emb
            )
        else:
            mutual_info = torch.tensor(0.0, device=cell_probs.device)

        # Second term: Symmetrized KL divergence between probability distributions
        # This encourages consistency between cell and grid bottleneck extractions
        kl_divergence = self._symmetrized_kl_divergence(cell_probs, grid_probs)

        # Compute IB loss (Equation 7)
        # -I(H_S^C; H_S^G) + β·D_SKL(...)
        loss = -mutual_info + self.beta * kl_divergence

        return loss

    def _estimate_mutual_information(self, emb1, emb2):
        """
        Estimate mutual information between two sets of embeddings.

        Uses normalized correlation as a proxy for mutual information.
        For Gaussian variables, MI = -0.5 * log(1 - ρ²) where ρ is correlation.

        Args:
            emb1 (torch.Tensor): First embeddings [batch_size, hidden_dim]
            emb2 (torch.Tensor): Second embeddings [batch_size, hidden_dim]

        Returns:
            torch.Tensor: Estimated mutual information
        """
        # Normalize embeddings
        emb1 = F.normalize(emb1, dim=1)
        emb2 = F.normalize(emb2, dim=1)

        # Compute cosine similarity (correlation for normalized vectors)
        batch_size = emb1.size(0)

        if batch_size > 1:
            # Compute correlation across the batch
            emb1_centered = emb1 - emb1.mean(dim=0, keepdim=True)
            emb2_centered = emb2 - emb2.mean(dim=0, keepdim=True)

            correlation = (emb1_centered * emb2_centered).sum() / (
                    torch.sqrt((emb1_centered ** 2).sum()) *
                    torch.sqrt((emb2_centered ** 2).sum()) + 1e-8
            )
        else:
            # For single sample, use cosine similarity
            correlation = (emb1 * emb2).sum()

        # Convert correlation to mutual information estimate
        # MI = -0.5 * log(1 - ρ²)
        correlation = torch.clamp(correlation, -0.99, 0.99)  # Prevent numerical issues
        mutual_info = -0.5 * torch.log(1 - correlation ** 2 + 1e-8)

        return mutual_info

    def _symmetrized_kl_divergence(self, p, q):
        """
        Compute symmetrized KL divergence between two probability distributions.

        D_SKL(p||q) = 0.5 * (KL(p||q) + KL(q||p))

        Args:
            p (torch.Tensor): First probability distribution
            q (torch.Tensor): Second probability distribution

        Returns:
            torch.Tensor: Symmetrized KL divergence
        """
        # Normalize to probability distributions
        p = F.softmax(p, dim=0)
        q = F.softmax(q, dim=0)

        # Add small constant for numerical stability
        eps = 1e-8
        p = p + eps
        q = q + eps

        # Re-normalize after adding epsilon
        p = p / p.sum()
        q = q / q.sum()

        # Compute KL(p||q) and KL(q||p)
        kl_p_q = torch.sum(p * torch.log(p / q))
        kl_q_p = torch.sum(q * torch.log(q / p))

        # Return symmetrized KL divergence
        return (kl_p_q + kl_q_p) / 2