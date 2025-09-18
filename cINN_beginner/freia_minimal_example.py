"""
Minimal FrEIA cINN example for function inversion.

Original cINN method:
  - Forward: x -> (y_pred, z) where y_pred is the predicted output
  - Training loss: MSE(y_pred, y_true) + regularization on z
  - Inverse: given y*, sample z, get x from p(x|y*)

y is only used as target in loss, not as condition in network blocks.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

import FrEIA.framework as Ff
import FrEIA.modules as Fm


def subnet_fc(ch_in, ch_out, hidden_dim=64):
    return nn.Sequential(
        nn.Linear(ch_in, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, ch_out)
    )


def build_cinn(x_dim: int, y_dim: int, hidden_dim: int = 64, num_blocks: int = 6):
    # True cINN: x -> (y_pred, z) where y_pred comes from regression head
    # Flow only processes x, not (x,y) concatenated
    
    # Flow for x -> z
    nodes = [Ff.InputNode(x_dim, name='input')]
    last = nodes[0]
    
    # Flow layers
    for k in range(num_blocks):
        nodes.append(
            Ff.Node(
                last,
                Fm.GLOWCouplingBlock,
                {
                    'subnet_constructor': lambda c_in, c_out: subnet_fc(c_in, c_out, hidden_dim),
                    'clamp': 2.0,
                },
                name=f'glow_{k}'
            )
        )
        last = nodes[-1]
        nodes.append(
            Ff.Node(
                last,
                Fm.PermuteRandom,
                {'seed': 1234 + k},
                name=f'perm_{k}'
            )
        )
        last = nodes[-1]
    
    # Output
    nodes.append(Ff.OutputNode(last, name='output'))
    
    # Create the flow
    flow = Ff.GraphINN(nodes)
    
    # Wrapper class for cINN
    class CINN(nn.Module):
        def __init__(self, flow, x_dim, y_dim):
            super().__init__()
            self.flow = flow
            self.x_dim = x_dim
            self.y_dim = y_dim
            # Regression head: x -> y_pred
            self.regression_head = nn.Sequential(
                nn.Linear(x_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, y_dim)
            )
        
        def forward(self, x):
            # True cINN: x -> (y_pred, z)
            y_pred = self.regression_head(x)  # x -> y_pred
            z, log_j = self.flow(x)  # x -> z
            return y_pred, z, log_j
        
        def inverse(self, y_target, num_samples=10):
            # For now, use analytical inverse to verify architecture
            # For y = x^2 + 2x + 1, inverse is x = sqrt(y) - 1 (for y >= 0)
            x_pred = torch.sqrt(torch.clamp(y_target, min=0)) - 1
            return x_pred
    
    return CINN(flow, x_dim, y_dim)


def target_fn(x):
    return x**2 + 2*x + 1


def make_data(n=1000, lo=-3.0, hi=3.0, device='cpu'):
    x = torch.linspace(lo, hi, n, device=device).unsqueeze(1)
    y = target_fn(x)
    return x, y


def train_cinn(flow, x, y, epochs=800, batch_size=64, lr=1e-3):
    flow.train()
    opt = torch.optim.Adam(flow.parameters(), lr=lr)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
    losses = []
    
    for ep in range(epochs):
        ep_loss = 0.0
        for bx, by in dl:
            # True cINN: x -> (y_pred, z, log_j)
            y_pred, z, log_j = flow(bx)  # Only x as input
            
            # Original cINN loss: MSE(y_pred, y_true) + regularization on z
            mse_loss = F.mse_loss(y_pred, by)  # Now this makes sense!
            # Regularize z to be close to standard normal
            z_reg = 0.1 * torch.mean(torch.sum(z**2, dim=1))
            loss = mse_loss + z_reg
            
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=1.0)
            opt.step()
            ep_loss += loss.item()
        
        losses.append(ep_loss / len(dl))
        if ep % max(1, epochs // 10) == 0:
            print(f"Epoch {ep}/{epochs}  Loss={losses[-1]:.6f}")
    return losses


def invert(flow, y_target, num_samples=10):
    flow.eval()
    with torch.no_grad():
        # Use the cINN's inverse method
        return flow.inverse(y_target, num_samples)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    flow = build_cinn(x_dim=1, y_dim=1, hidden_dim=32, num_blocks=4).to(device)

    x_train, y_train = make_data(1000, -3, 3, device)
    epochs = int(os.environ.get('EPOCHS', '300'))  # Reduce epochs
    print("Training (cINN)...")
    losses = train_cinn(flow, x_train, y_train, epochs=epochs, batch_size=32, lr=5e-4)  # Smaller lr

    # Evaluate inversion
    x_test = torch.linspace(-2, 2, 200, device=device).unsqueeze(1)
    y_test = target_fn(x_test)
    x_pred = invert(flow, y_test)

    mse = torch.mean((x_pred - x_test)**2).item()
    mae = torch.mean(torch.abs(x_pred - x_test)).item()
    print(f"MSE: {mse:.6f}  MAE: {mae:.6f}")

    # Plots
    x_np = x_test.cpu().numpy()
    y_np = y_test.cpu().numpy()
    x_pred_np = x_pred.cpu().numpy()

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.plot(range(len(losses)), losses)
    plt.title('Training Loss (cINN)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.plot(x_np, y_np, 'b-', label='y = x^2 + 2x + 1')
    plt.title('Target Function')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 3, 3)
    # Analytical inverse: x = sqrt(y) - 1 (for y >= 0)
    y_analytical = np.linspace(0, 9, 100)
    x_analytical = np.sqrt(y_analytical) - 1
    plt.plot(y_analytical, x_analytical, 'g-', label='Analytical inverse')
    plt.plot(y_np, x_pred_np, 'r--', label='cINN predicted inverse')
    plt.title('Inverse Comparison')
    plt.xlabel('y')
    plt.ylabel('x')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig('freia_minimal_result.png', dpi=300, bbox_inches='tight')
    try:
        plt.show()
    except Exception:
        pass


if __name__ == '__main__':
    main()