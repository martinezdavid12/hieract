import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Efficient3DModel(nn.Module):
    """Optimized 3D CNN model for medical imaging."""
    
    def __init__(self, in_channels=2, out_dim=1, dropout_rate=0.1):
        super().__init__()
        
        # Feature extraction backbone
        self.features = nn.Sequential(
            # Block 1: [B, 2, D, H, W] -> [B, 32, D/2, H/2, W/2]
            nn.Conv3d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout_rate),
            
            # Block 2: [B, 32, D/2, H/2, W/2] -> [B, 64, D/4, H/4, W/4]
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout_rate),
            
            # Block 3: [B, 64, D/4, H/4, W/4] -> [B, 128, D/8, H/8, W/8]
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout_rate),
            
            # Block 4: [B, 128, D/8, H/8, W/8] -> [B, 256, D/16, H/16, W/16]
            nn.Conv3d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
        )
        
        # Global pooling and classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),  # [B, 256, 1, 1, 1]
            nn.Flatten(),             # [B, 256]
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, out_dim)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x






class PatchEmbed3D(nn.Module):
    """3D patch embedding via strided Conv3d (patch_size, stride) to produce token grid.

    Produces token features and associated normalized 3D coordinates in [-1, 1].
    """
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 8, stride: int = 4):
        super().__init__()
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=patch_size, stride=stride, padding=0)
        self.patch_size = patch_size
        self.stride = stride

    def forward(self, x: torch.Tensor):
        # x: [B, C, D, H, W]
        feat = self.proj(x)  # [B, E, D', H', W']
        b, e, d, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # [B, N, E]

        # Coordinates of patch centers in normalized space [-1, 1]
        device = x.device
        zs = torch.linspace(-1.0, 1.0, steps=d, device=device)
        ys = torch.linspace(-1.0, 1.0, steps=h, device=device)
        xs = torch.linspace(-1.0, 1.0, steps=w, device=device)
        zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing='ij')  # [D', H', W']
        coords = torch.stack([xx, yy, zz], dim=-1).view(-1, 3).unsqueeze(0).expand(b, -1, -1)  # [B, N, 3]
        return tokens, coords, (d, h, w)


class CoordinateEncoding(nn.Module):
    """MLP-based positional encoding of 3D coordinates to match feature dimension."""
    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, dim)
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(coords)


class VariationalToken(nn.Module):
    """Bayesian token via reparameterization per token feature vector."""
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.mu = nn.Linear(dim, dim)
        self.logvar = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        mu = self.mu(x)
        logvar = self.logvar(x)
        # Clamp logvar to prevent exp() overflow
        logvar = torch.clamp(logvar, min=-10, max=10)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        sample = mu + eps * std
        sample = self.dropout(sample)
        return sample, mu, logvar


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class CircuitAttention(nn.Module):
    """Multi-head attention with geometry-aware, circuit-specific bias per head.

    Bias: alpha*(-D) + beta*A + gamma*H + Lambda_k
    - D: pairwise Euclidean distance of token centers
    - A: kNN adjacency (binary)
    - H: hemisphere bias (same hemisphere +1, cross -1) via x-coordinate sign
    - Lambda_k: learnable bias matrix per head (shared across batches)
    """
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1, knn: int = 8):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.dk = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.knn = knn

        # Geometry coefficients per head
        self.alpha = nn.Parameter(torch.zeros(num_heads))
        self.beta = nn.Parameter(torch.zeros(num_heads))
        self.gamma = nn.Parameter(torch.zeros(num_heads))

        # Circuit-specific bias Lambda_k per head (initialized small). We will resize at runtime.
        self.register_parameter('lambda_bias', None)

    def _compute_biases(self, coords: torch.Tensor, n_tokens: int, device: torch.device):
        # coords: [B, N, 3] in [-1, 1]
        with torch.no_grad():
            # Use first batch for geometry; assume same grid per sample
            c = coords[0]  # [N, 3]
            diff = c.unsqueeze(1) - c.unsqueeze(0)  # [N, N, 3]
            D = torch.sqrt(torch.clamp((diff ** 2).sum(-1), min=1e-9))  # [N, N]

            # kNN adjacency (including self)
            knn = min(self.knn, n_tokens)
            _, idx = torch.topk(-D, k=knn, dim=-1)  # nearest have smallest distance
            A = torch.zeros_like(D)
            A.scatter_(1, idx, 1.0)

            # Hemisphere bias by x sign
            xsign = torch.sign(torch.clamp(c[:, 0], min=-1.0, max=1.0) + 1e-6)
            H = (xsign.unsqueeze(1) * xsign.unsqueeze(0))  # same sign -> +1, else -1

        return D.to(device), A.to(device), H.to(device)

    def forward(self, x: torch.Tensor, coords: torch.Tensor):
        # x: [B, N, C], coords: [B, N, 3]
        b, n, c = x.shape
        q = self.q_proj(x).view(b, n, self.num_heads, self.dk).transpose(1, 2)  # [B, H, N, dk]
        k = self.k_proj(x).view(b, n, self.num_heads, self.dk).transpose(1, 2)  # [B, H, N, dk]
        v = self.v_proj(x).view(b, n, self.num_heads, self.dk).transpose(1, 2)  # [B, H, N, dk]

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dk)  # [B, H, N, N]

        # Geometry-aware biases
        D, A, H = self._compute_biases(coords, n, x.device)  # [N, N] each
        # Ensure Lambda bias exists and sized
        if self.lambda_bias is None or self.lambda_bias.shape != (self.num_heads, n, n):
            lambda_bias = nn.Parameter(torch.zeros(self.num_heads, n, n, device=x.device))
            nn.init.normal_(lambda_bias, mean=0.0, std=1e-3)
            self.lambda_bias = lambda_bias

        # Combine per head
        bias = (
            self.alpha.view(1, self.num_heads, 1, 1) * (-D.view(1, 1, n, n)) +
            self.beta.view(1, self.num_heads, 1, 1) * (A.view(1, 1, n, n)) +
            self.gamma.view(1, self.num_heads, 1, 1) * (H.view(1, 1, n, n)) +
            self.lambda_bias.view(1, self.num_heads, n, n)
        )  # [1, H, N, N]

        attn_scores = attn_scores + bias
        # Add small epsilon to prevent NaN from -inf
        attn_scores = attn_scores.masked_fill(attn_scores == float('-inf'), -1e9)
        attn = F.softmax(attn_scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)  # [B, H, N, dk]
        out = out.transpose(1, 2).contiguous().view(b, n, c)
        out = self.o_proj(out)
        return out, attn


class HieraCTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1, knn: int = 8):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CircuitAttention(dim, num_heads, dropout=dropout, knn=knn)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, int(dim * mlp_ratio), dropout=dropout)

    def forward(self, x: torch.Tensor, coords: torch.Tensor):
        y, attn = self.attn(self.norm1(x), coords)
        x = x + y
        x = x + self.ffn(self.norm2(x))
        return x, attn


class GlobalGatedContext(nn.Module):
    """Confidence-gated global context integration.

    For simplicity, we use a single global token G (mean of tokens) and cross-attend via a learned linear map.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.conf_proj = nn.Linear(dim, 1)
        self.cross_k = nn.Linear(dim, dim)
        self.cross_v = nn.Linear(dim, dim)
        self.cross_q = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor):
        # x: [B, N, C]
        b, n, c = x.shape
        G = x.mean(dim=1)  # [B, C]
        conf = torch.sigmoid(self.conf_proj(x))  # [B, N, 1]
        gate = 1.0 - conf  # higher gate when low confidence

        q = self.cross_q(x)  # [B, N, C]
        k = self.cross_k(G).unsqueeze(1)  # [B, 1, C]
        v = self.cross_v(G).unsqueeze(1)  # [B, 1, C]
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(c), dim=-1)  # [B, N, 1]
        ctx = attn * v  # [B, N, C]
        return x + gate * ctx


class HieraCT(nn.Module):
    """Hierarchical Circuit Transformer (simplified practical implementation).

    This implementation follows the proposal's main ideas:
    - Patch-level tokenization with coordinate encoding
    - Geometry-aware circuit-specialized attention heads with sparsity bias parameters
    - Variational (Bayesian) token representations via reparameterization
    - Confidence-gated global context integration

    Forward returns a dict with:
      - logits: [B, num_classes]
      - attn_maps: list of attention tensors per block [B, H, N, N]
    """
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        d_model: int = 256,
        n_heads: int = 8,
        depth: int = 6,
        patch_size: int = 8,
        patch_stride: int = 8,
        dropout: float = 0.1,
        encoder_out_ch: int = 128,
        num_rois: int = 95,
    ):
        super().__init__()
        # Use only the intensity channel for feature embedding; masks are consumed separately
        self.embed = PatchEmbed3D(1, d_model, patch_size=patch_size, stride=patch_stride)
        self.coord_enc = CoordinateEncoding(d_model)
        self.var_token = VariationalToken(d_model, dropout=dropout)
        self.blocks = nn.ModuleList([
            HieraCTBlock(d_model, n_heads, mlp_ratio=4.0, dropout=dropout, knn=8)
            for _ in range(depth)
        ])
        self.global_ctx = GlobalGatedContext(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )

        # Region ID embedding (0 background + 1..num_rois)
        self.region_embed = nn.Embedding(num_rois + 1, d_model)

        # Learned patch-to-ROI attention scorer over [token; coord_enc]
        self.patch_agg_scorer = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, 1)
        )

        # Regularization strength placeholders (could be used in loss externally)
        self.lambda_kl = 1e-4
        self.lambda_circuit = 1e-3

        # Initialize
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv3d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        # x: [B, C, D, H, W] where channel 0 = intensity, channel 1 (optional) = ROI labels 0..num_rois
        tokens, coords, grid_shape = self.embed(x[:, :1, ...])
        coord_phi = self.coord_enc(coords)
        tokens = tokens + coord_phi
        
        # Debug: Check for NaN after patch embedding
        if torch.isnan(tokens).any():
            print("NaN detected after patch embedding + coord encoding")
            print(f"Tokens stats: min={tokens.min():.6f}, max={tokens.max():.6f}, mean={tokens.mean():.6f}")
            print(f"Coord_phi stats: min={coord_phi.min():.6f}, max={coord_phi.max():.6f}, mean={coord_phi.mean():.6f}")

        # Sample ROI id at patch center from label channel if present
        b, n, _ = coords.shape
        d0, h0, w0 = x.shape[-3:]
        xs = ((coords[..., 0] + 1) * 0.5 * (w0 - 1)).round().clamp(0, w0 - 1).long()
        ys = ((coords[..., 1] + 1) * 0.5 * (h0 - 1)).round().clamp(0, h0 - 1).long()
        zs = ((coords[..., 2] + 1) * 0.5 * (d0 - 1)).round().clamp(0, d0 - 1).long()
        if x.size(1) > 1:
            label_vol = x[:, 1, ...]
            roi_ids = label_vol[torch.arange(b, device=x.device).unsqueeze(1), zs, ys, xs]
            # ensure integer indices in [0, num_rois]
            max_idx = self.region_embed.num_embeddings - 1
            roi_ids = roi_ids.clamp(min=0, max=max_idx).long()
        else:
            roi_ids = torch.zeros(b, n, dtype=torch.long, device=x.device)
        tokens = tokens + self.region_embed(roi_ids)

        # Variational token reparameterization (patch-level)
        tokens, mu, logvar = self.var_token(tokens)
        
        # Debug: Check for NaN after variational tokens
        if torch.isnan(tokens).any():
            print("NaN detected after variational token reparameterization")
            print(f"Tokens stats: min={tokens.min():.6f}, max={tokens.max():.6f}, mean={tokens.mean():.6f}")
            print(f"Mu stats: min={mu.min():.6f}, max={mu.max():.6f}, mean={mu.mean():.6f}")
            print(f"Logvar stats: min={logvar.min():.6f}, max={logvar.max():.6f}, mean={logvar.mean():.6f}")

        # Learned patch-to-ROI aggregation: masked softmax per ROI over token scores
        b, n, cdim = tokens.shape
        R = self.region_embed.num_embeddings  # includes background index 0
        # Token scores s_i using scorer over [feat; coord_phi]
        s = self.patch_agg_scorer(torch.cat([tokens, coord_phi], dim=-1))  # [B, N, 1]
        # Build one-hot membership mask M: [B, N, R]
        M = nn.functional.one_hot(roi_ids.clamp(min=0, max=R - 1), num_classes=R).to(tokens.dtype)
        # Stabilize softmax: masked logits per ROI
        masked_logits = s.expand(-1, -1, R) + torch.log(M + 1e-9)
        w = torch.softmax(masked_logits, dim=1)  # [B, N, R], along tokens
        # Zero-out non-members exactly and NaN-safe
        w = w * M
        w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        # ROI tokens: weighted sum over tokens via bmm
        w_rt = w.transpose(1, 2).contiguous()  # [B, R, N]
        roi_tokens = torch.bmm(w_rt, tokens)  # [B, R, C]
        # ROI presence and counts
        ones_n1 = tokens.new_ones(b, n, 1)
        roi_counts = torch.bmm(w_rt, ones_n1).clamp(min=1e-6)  # [B, R, 1]
        roi_tokens = roi_tokens / roi_counts
        # ROI centroid coordinates: weighted mean of coords per ROI
        roi_coords = torch.bmm(w_rt, coords) / roi_counts  # [B, R, 3]
        # Per-token normalized weight within its ROI (for interpretability)
        patch_weights = (w * M).sum(dim=2)  # [B, N]
        
        # Debug: Check for NaN after ROI aggregation
        if torch.isnan(roi_tokens).any():
            print("NaN detected after ROI aggregation")
            print(f"ROI tokens stats: min={roi_tokens.min():.6f}, max={roi_tokens.max():.6f}, mean={roi_tokens.mean():.6f}")
            print(f"Weights w stats: min={w.min():.6f}, max={w.max():.6f}, mean={w.mean():.6f}")
            print(f"ROI counts stats: min={roi_counts.min():.6f}, max={roi_counts.max():.6f}, mean={roi_counts.mean():.6f}")

        attn_maps = []
        x_seq = roi_tokens
        for blk in self.blocks:
            x_seq, attn = blk(x_seq, roi_coords)
            attn_maps.append(attn)

        x_seq = self.global_ctx(x_seq)
        x_seq = self.norm(x_seq)

        # Mean pool over ROI tokens excluding empty ones
        present = (roi_counts.squeeze(-1) > 0).float()  # [B, R]
        denom = present.sum(dim=1, keepdim=True).clamp(min=1.0)
        cls = (x_seq * present.unsqueeze(-1)).sum(dim=1) / denom
        logits = self.classifier(cls)
        
        # Debug: Check for NaN in final predictions
        if torch.isnan(logits).any():
            print("NaN detected in final logits")
            print(f"Logits stats: min={logits.min():.6f}, max={logits.max():.6f}, mean={logits.mean():.6f}")
            print(f"CLS stats: min={cls.min():.6f}, max={cls.max():.6f}, mean={cls.mean():.6f}")
            print(f"Present stats: min={present.min():.6f}, max={present.max():.6f}, mean={present.mean():.6f}")

        return {
            "logits": logits,
            "attn_maps": attn_maps,
            "token_mu": mu,
            "token_logvar": logvar,
            "grid_shape": grid_shape,
            "roi_ids": roi_ids,
            "patch_weights": patch_weights,
            "roi_coords": roi_coords,
        }


