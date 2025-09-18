FrEIA INN Minimal Project
=========================

This is a minimal example of using FrEIA to build an invertible neural network (INN) for function inversion.

What it does
- Learns and inverts y = x^2 + 2x + 1 on [-3, 3]
- Uses FrEIA GraphINN with GLOW coupling blocks
- Includes a single runnable script and a runner

Install
```
pip install -r requirements.txt
```

Run
```
python run_examples.py
```

Customize
- Training epochs: set env var EPOCHS (default 800)
  - Windows CMD: `set EPOCHS=400`
  - PowerShell: `$env:EPOCHS=400`
- GPU: if available, it will auto use CUDA

Files
- `freia_minimal_example.py`: single example
- `run_examples.py`: tiny runner to execute the example


