"""
Reininger & Wolf (1990) - Nonlinear Prediction of Stochastic Processes Using Neural Networks

Processes (Table 1):
  1. y(n) = x(n) + 0.9*y(n-1)                              [linear AR(1)]
  2. y(n) = x(n) + 0.21*y(n-1)^2                           [nonlinear AR(1), quadratic]
  3. y(n) = x(n) + 3*tanh(3*y(n-1))                        [nonlinear AR(1), tanh]
  4. y(n) = x(n) + 3*tanh(3*y(n-1)) + 3*sin(y(n-2))        [nonlinear AR(2)]

x(n) ~ N(0,1) i.i.d. — the innovations (driving white Gaussian noise).

G_opt = 10*log10( E[y^2] / E[x^2] )          [theoretical upper bound]
G_lin = 10*log10( E[y^2] / MSE_linear )       [Wiener filter baseline]
G_net = 10*log10( E[y^2] / MSE_network )      [network prediction gain]

Usage:
  python reininger_wolf_1990.py                  # all equations, sweep hidden layers
  python reininger_wolf_1990.py 1                # equation 1 only, sweep layers
  python reininger_wolf_1990.py 2 3              # equations 2 and 3, sweep layers
  python reininger_wolf_1990.py --layers 1       # all equations, exactly 1 hidden layer
  python reininger_wolf_1990.py 3 --layers 2     # equation 3, exactly 2 hidden layers
  python reininger_wolf_1990.py 1 2 --layers 0   # equations 1 & 2, no hidden layers (linear)
  python reininger_wolf_1990.py --seed 7          # all equations, data seed=7
  python reininger_wolf_1990.py 3 --layers 1 --seed 123
"""

import sys
import numpy as np


# ===========================================================================
# 1. Process generators
# ===========================================================================

def generate(eq_no, N=1002, seed=42):
    """
    Generate N samples. Returns (y, x) both length-N arrays.
    y[0] (and y[1] for AR(2)) drawn from N(0,1) as initial conditions.
    x[n] ~ N(0,1) i.i.d. for n >= 1.
    """
    rng = np.random.default_rng(seed)
    y = np.zeros(N)
    x = rng.normal(0, 0.1, N)

    if eq_no == 1:
        y[0] = rng.normal(0, 1)
        for n in range(1, N):
            y[n] = x[n] + 0.9 * y[n-1]

    elif eq_no == 2:
        y[0] = rng.normal(0, 1)
        for n in range(1, N):
            y[n] = x[n] + 0.21 * y[n-1]**2

    elif eq_no == 3:
        y[0] = rng.normal(0, 1)
        for n in range(1, N):
            y[n] = x[n] + 3.0 * np.tanh(3.0 * y[n-1])

    elif eq_no == 4:
        y[0] = rng.normal(0, 1)
        y[1] = x[1] + 3.0 * np.tanh(3.0 * y[0])
        for n in range(2, N):
            y[n] = x[n] + 3.0 * np.tanh(3.0 * y[n-1]) + 3.0 * np.sin(y[n-2])

    return y, x


PRED_ORDER = {1: 1, 2: 1, 3: 1, 4: 2}

EQ_NAMES = {
    1: "y(n) = x(n) + 0.9*y(n-1)",
    2: "y(n) = x(n) + 0.21*y(n-1)^2",
    3: "y(n) = x(n) + 3*tanh(3*y(n-1))",
    4: "y(n) = x(n) + 3*tanh(3*y(n-1)) + 3*sin(y(n-2))",
}

EQ_CONFIGS = {
    # eq_no: (hidden_neurons_per_layer, lr, max_epochs, hidden_layer_counts_to_try)
    1: (1,  0.020,  5000, [0, 1, 2, 3]),
    2: (2,  0.005,  5000, [0, 1, 2]),     # tries h=1 and h=2 for >0 hidden
    3: (1,  0.005,  8000, [0, 1, 2]),
    4: (8,  0.003,  8000, [0, 1, 2]),
}


def make_dataset(y, p):
    """n (input, target) pairs: X[i] = y[i:i+p], T[i] = y[i+p]."""
    n = len(y) - p
    X = np.array([y[i:i+p] for i in range(n)])
    T = y[p:p+n]
    return X, T


# ===========================================================================
# 2. MLP — vectorized batch forward/backward + momentum
# ===========================================================================

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_d(z):
    s = sigmoid(z)
    return s * (1.0 - s)


class MLP:
    """
    Arbitrary-depth MLP.
      layer_sizes: e.g. [1, 4, 1]  (input, hidden..., output)
      W[l] shape: (n_out, n_in+1)  — last column = bias weights
      Hidden layers: sigmoid.  Output layer: linear.
    """

    INITS = ("uniform", "normal", "ones", "neg_ones", "twos", "neg_twos",
             "zeros", "xavier", "he")

    def __init__(self, layer_sizes, lr=0.01, momentum=0.9, seed=0, init="normal"):
        rng = np.random.default_rng(seed)
        self.lr  = lr
        self.mom = momentum
        self.W, self.V = [], []
        for i in range(len(layer_sizes) - 1):
            ni, no = layer_sizes[i], layer_sizes[i+1]
            shape = (no, ni + 1)
            if   init == "uniform":   W = rng.uniform(0, 1, shape)
            elif init == "normal":    W = rng.normal(0, 1, shape)
            elif init == "ones":      W = np.ones(shape)
            elif init == "neg_ones":  W = -np.ones(shape)
            elif init == "twos":      W = np.full(shape, 2.0)
            elif init == "neg_twos":  W = np.full(shape, -2.0)
            elif init == "zeros":     W = np.zeros(shape)
            elif init == "xavier":    W = rng.uniform(-np.sqrt(6/(ni+no)), np.sqrt(6/(ni+no)), shape)
            elif init == "he":        W = rng.normal(0, np.sqrt(2/ni), shape)
            else:
                raise ValueError(f"Unknown init '{init}'. Choose from: {MLP.INITS}")
            self.W.append(W)
            self.V.append(np.zeros(shape))

    def weights_copy(self):
        return [w.copy() for w in self.W]

    @staticmethod
    def _aug(A):
        return np.column_stack([A, np.ones(len(A))])

    def forward(self, X):
        acts, nets = [X], []
        cur = X
        for l, W in enumerate(self.W):
            net = self._aug(cur) @ W.T
            nets.append(net)
            out = net if l == len(self.W)-1 else sigmoid(net)
            acts.append(out)
            cur = out
        return acts, nets

    def train_epoch(self, X, T):
        N = len(X)
        acts, nets = self.forward(X)
        nw = len(self.W)
        deltas = [None] * nw
        deltas[-1] = (T.reshape(-1, 1) - acts[-1])
        for l in range(nw-2, -1, -1):
            W_no_bias = self.W[l+1][:, :-1]
            deltas[l] = sigmoid_d(nets[l]) * (deltas[l+1] @ W_no_bias)
        for l in range(nw):
            grad = (deltas[l].T @ self._aug(acts[l])) / N
            self.V[l] = self.mom * self.V[l] + self.lr * grad
            self.W[l] += self.V[l]

    def predict(self, X):
        acts, _ = self.forward(np.atleast_2d(X))
        return acts[-1].flatten()

    def mse(self, X, T):
        return float(np.mean((T - self.predict(X))**2))


# ===========================================================================
# 3. Training — returns full loss history
# ===========================================================================

def train(model, Xn, Tn, max_epochs=5000, tol=1e-7, patience=100):
    """
    Full-batch GD with momentum until convergence.
    Convergence: rel. MSE improvement < tol for `patience` consecutive epochs.

    Returns
    -------
    history : list of float
        MSE at every epoch (index 0 = before any training, index k = after epoch k).
    converged_at : int
        Epoch at which convergence was declared (= max_epochs if not converged).
    """
    history = [model.mse(Xn, Tn)]
    prev, stale = history[0], 0

    for ep in range(max_epochs):
        model.train_epoch(Xn, Tn)
        curr = model.mse(Xn, Tn)
        history.append(curr)
        rel = abs(prev - curr) / (abs(prev) + 1e-15)
        if rel < tol:
            stale += 1
            if stale >= patience:
                return history, ep + 1
        else:
            stale = 0
        prev = curr

    return history, max_epochs


# ===========================================================================
# 4. Metrics
# ===========================================================================

def gain(ey2, mse_val):
    return 10.0 * np.log10(ey2 / max(mse_val, 1e-15))

def wiener(X, T, ey2):
    Xb = np.column_stack([X, np.ones(len(X))])
    w, _, _, _ = np.linalg.lstsq(Xb, T, rcond=None)
    mse_lin = float(np.mean((T - Xb @ w)**2))
    return mse_lin, gain(ey2, mse_lin)


# ===========================================================================
# 5. Run one architecture and log everything
# ===========================================================================

def run_and_log(eq_no, layer_sizes, lr, max_epochs, momentum=0.9, patience=100, seed=42, init="normal", weight_seed=0, n_samples=1000):
    """
    Full experiment for one (equation, architecture) pair.
    Prints detailed log: input stats, initial weights, loss history, final weights.
    Returns summary dict.
    """
    p   = PRED_ORDER[eq_no]
    y, x = generate(eq_no, N=p + n_samples, seed=seed)
    X, T = make_dataset(y, p)
    x_tr = x[p:p+n_samples]

    ey2  = float(np.mean(T**2))
    ex2  = float(np.mean(x_tr**2))
    G_opt  = 10.0 * np.log10(ey2 / ex2)
    _, G_lin = wiener(X, T, ey2)
    mse_mean = float(np.var(T))          # MSE of always predicting E[y]
    G_mean = gain(ey2, mse_mean)

    # Normalise for training
    Xmu, Xsd = float(X.mean()), float(X.std()) + 1e-9
    Tmu, Tsd = float(T.mean()), float(T.std()) + 1e-9
    Xn = (X - Xmu) / Xsd
    Tn = (T - Tmu) / Tsd

    arch_s = "[" + "->".join(str(s) for s in layer_sizes) + "]"
    bar = "─" * 64

    print(bar)
    print(f"Eq.{eq_no} | arch {arch_s} | lr={lr} | momentum={momentum} | max_epochs={max_epochs}")
    print(bar)

    # --- Input data ---
    print("\n[INPUT DATA]")
    print(f"  Process      : {EQ_NAMES[eq_no]}")
    print(f"  Seed         : {seed}")
    print(f"  N pairs      : {n_samples}   (prediction order p={p})")
    print(f"  y sequence   : first 10 values = {np.round(y[:10], 4).tolist()}")
    print(f"  x sequence   : first 10 values = {np.round(x[:10], 4).tolist()}")
    print(f"  X (inputs)   : shape {X.shape},  "
          f"min={X.min():.4f}  max={X.max():.4f}  "
          f"mean={X.mean():.4f}  std={X.std():.4f}")
    print(f"  T (targets)  : shape {T.shape},  "
          f"min={T.min():.4f}  max={T.max():.4f}  "
          f"mean={T.mean():.4f}  std={T.std():.4f}")
    print(f"  E[y^2]       : {ey2:.4f}")
    print(f"  E[x^2]       : {ex2:.4f}")
    print(f"  G_opt        : {G_opt:.4f} dB")
    print(f"  G_mean       : {G_mean:.4f} dB")
    print(f"  G_lin        : {G_lin:.4f} dB")
    print(f"  Normalisation: X -> (X - {Xmu:.4f}) / {Xsd:.4f}")
    print(f"                 T -> (T - {Tmu:.4f}) / {Tsd:.4f}")

    # --- Build model and snapshot initial weights ---
    model = MLP(layer_sizes, lr=lr, momentum=momentum, seed=weight_seed, init=init)
    W_init = model.weights_copy()

    print("\n[INITIAL WEIGHTS]  (shape: n_out x (n_in + 1), last col = bias)")
    for l, W in enumerate(W_init):
        print(f"  W[{l}] shape={W.shape}")
        print(f"  {np.round(W, 6)}")

    preds_init_n = model.predict(Xn)
    mse_init_n   = float(np.mean((Tn - preds_init_n)**2))
    mse_init_orig = mse_init_n * Tsd**2
    G_init = gain(ey2, mse_init_orig)
    print(f"\n  G_init (before training) : {G_init:.4f} dB  "
          f"(MSE in original space = {mse_init_orig:.6f})")

    # --- Train ---
    print("\n[TRAINING]")
    history_n, converged_at = train(model, Xn, Tn, max_epochs=max_epochs, patience=patience)

    # Convert normalised MSE history to gain history in original space
    history_orig = [h * Tsd**2 for h in history_n]
    G_history    = [gain(ey2, m) for m in history_orig]

    print(f"  Converged at epoch : {converged_at}")
    print(f"  Total epochs run   : {len(history_n) - 1}")
    print()

    # Print full loss log — epoch, MSE (normalised), MSE (original), G_net
    print(f"  {'epoch':>7}  {'MSE_norm':>12}  {'MSE_orig':>12}  {'G_net (dB)':>12}")
    print(f"  {'-------':>7}  {'--------':>12}  {'--------':>12}  {'----------':>12}")

    # Always print epoch 0 (init), then every 10% of converged_at, then final
    n_ep = len(history_n) - 1
    checkpoints = sorted(set(
        [0]
        + list(range(0, n_ep+1, max(1, n_ep // 20)))
        + [n_ep]
    ))
    for ep in checkpoints:
        print(f"  {ep:>7}  {history_n[ep]:>12.6f}  {history_orig[ep]:>12.6f}  {G_history[ep]:>12.4f}")

    # --- Final weights ---
    W_final = model.weights_copy()
    print("\n[FINAL WEIGHTS]")
    for l, W in enumerate(W_final):
        print(f"  W[{l}] shape={W.shape}")
        print(f"  {np.round(W, 6)}")

    G_final = G_history[-1]
    print(f"\n  G_net (after training) : {G_final:.4f} dB  "
          f"(MSE in original space = {history_orig[-1]:.6f})")
    print(f"  G_mean                 : {G_mean:.4f} dB")
    print(f"  G_lin                  : {G_lin:.4f} dB")
    print(f"  G_opt                  : {G_opt:.4f} dB")
    print(f"  Gap to G_opt           : {G_opt - G_final:.4f} dB")

    return {
        "eq": eq_no, "arch": layer_sizes,
        "G_opt": G_opt, "G_lin": G_lin, "G_mean": G_mean,
        "G_init": G_init, "G_net": G_final,
        "converged_at": converged_at,
        "G_history": G_history,
    }


# ===========================================================================
# 6. Main
# ===========================================================================

def _pop_flag(args, flag, cast, default, name):
    """Remove --flag VALUE from args list and return (remaining_args, value)."""
    if flag not in args:
        return args, default
    idx = args.index(flag)
    try:
        val = cast(args[idx + 1])
    except (IndexError, ValueError):
        print(f"{flag} requires a {name} argument")
        sys.exit(1)
    return args[:idx] + args[idx+2:], val


if __name__ == "__main__":
    # Flags (all optional — defaults come from EQ_CONFIGS per equation):
    #   positional 1-4   equations to run
    #   --layers  N      number of hidden layers (overrides per-eq default sweep)
    #   --seed    N      RNG seed for data generation          (default: 42)
    #   --epochs  N      max training epochs                   (default: per-eq)
    #   --lr      F      learning rate                         (default: per-eq)
    #   --momentum F     SGD momentum                          (default: 0.9)
    #   --patience N     consecutive stale epochs before stop  (default: 100)
    #   --init STR       weight init scheme                    (default: normal)
    #   --wseed N        RNG seed for weight initialisation    (default: 0)
    #   --nsamples N     number of (input, target) pairs       (default: 1000)
    #                    choices: uniform normal ones neg_ones twos neg_twos
    #                             zeros xavier he
    #
    # Examples:
    #   python reininger_wolf_1990.py 3 --layers 1 --epochs 2000 --lr 0.01
    #   python reininger_wolf_1990.py --seed 7 --momentum 0.95
    #   python reininger_wolf_1990.py 1 2 --layers 0 --lr 0.05 --epochs 500

    args = sys.argv[1:]
    args, fixed_layers   = _pop_flag(args, "--layers",   int,   None,  "non-negative integer")
    args, data_seed      = _pop_flag(args, "--seed",     int,   42,    "integer")
    args, fixed_epochs   = _pop_flag(args, "--epochs",   int,   None,  "integer")
    args, fixed_lr       = _pop_flag(args, "--lr",       float, None,  "float")
    args, fixed_mom      = _pop_flag(args, "--momentum", float, None,  "float")
    args, fixed_patience = _pop_flag(args, "--patience", int,   None,  "integer")
    args, fixed_init     = _pop_flag(args, "--init",     str,   None,  "string")
    args, fixed_wseed    = _pop_flag(args, "--wseed",    int,   None,  "integer")
    args, fixed_nsamples = _pop_flag(args, "--nsamples", int,   None,  "integer")
    do_generate = "--generate" in args
    if do_generate:
        args = [a for a in args if a != "--generate"]

    if fixed_init is not None and fixed_init not in MLP.INITS:
        print(f"--init must be one of: {' '.join(MLP.INITS)}")
        sys.exit(1)

    if fixed_layers is not None and fixed_layers < 0:
        print("--layers must be >= 0")
        sys.exit(1)

    try:
        eqs_to_run = [int(a) for a in args] if args else [1, 2, 3, 4]
        assert all(e in (1, 2, 3, 4) for e in eqs_to_run)
    except (ValueError, AssertionError):
        print("Usage: python reininger_wolf_1990.py [1-4 ...] [--layers N] "
              "[--seed N] [--epochs N] [--lr F] [--momentum F]")
        sys.exit(1)

    if do_generate:
        n = fixed_nsamples if fixed_nsamples is not None else 1000
        print(f"{'Eq':<4} {'N':>6}  {'x':^36}  {'y':^36}")
        print(f"{'':4} {'':6}  {'min':>8} {'max':>8} {'mean':>8} {'std':>8}  "
              f"{'min':>8} {'max':>8} {'mean':>8} {'std':>8}")
        print("-" * 86)
        for eq in eqs_to_run:
            p = PRED_ORDER[eq]
            y, x = generate(eq, N=p + n, seed=data_seed)
            x = x[p:]
            y = y[p:]
            print(f"{eq:<4} {n:>6}  "
                  f"{x.min():>8.3f} {x.max():>8.3f} {x.mean():>8.3f} {x.std():>8.3f}  "
                  f"{y.min():>8.3f} {y.max():>8.3f} {y.mean():>8.3f} {y.std():>8.3f}")
        sys.exit(0)

    print("=" * 64)
    print("Reininger & Wolf (1990) — Nonlinear Prediction via MLP")
    print("=" * 64)
    print(f"Running equations : {eqs_to_run}")
    print(f"Hidden layers     : {fixed_layers if fixed_layers is not None else 'sweep (default per equation)'}")
    print(f"Data seed         : {data_seed}")
    print(f"Max epochs        : {fixed_epochs if fixed_epochs is not None else 'default per equation'}")
    print(f"Learning rate     : {fixed_lr if fixed_lr is not None else 'default per equation'}")
    print(f"Momentum          : {fixed_mom if fixed_mom is not None else '0.9 (default)'}")
    print(f"Patience          : {fixed_patience if fixed_patience is not None else '100 (default)'}")
    print(f"Weight init       : {fixed_init if fixed_init is not None else 'normal (default)'}")
    print(f"Weight seed       : {fixed_wseed if fixed_wseed is not None else '0 (default)'}")
    print(f"N samples         : {fixed_nsamples if fixed_nsamples is not None else '1000 (default)'}")
    print()

    summary_rows = []

    for eq in eqs_to_run:
        h_per_layer, lr, max_ep, n_hid_list = EQ_CONFIGS[eq]

        # Apply overrides
        if fixed_layers  is not None: n_hid_list = [fixed_layers]
        if fixed_epochs  is not None: max_ep     = fixed_epochs
        if fixed_lr      is not None: lr         = fixed_lr

        # For eq 2, also try 1 hidden neuron alongside 2
        if eq == 2:
            archs = []
            for n_hid in n_hid_list:
                if n_hid == 0:
                    archs.append([1, 1])
                else:
                    archs.append([1] + [1]*n_hid + [1])
                    archs.append([1] + [2]*n_hid + [1])
        else:
            p = PRED_ORDER[eq]
            archs = []
            for n_hid in n_hid_list:
                if n_hid == 0:
                    archs.append([p, 1])
                else:
                    archs.append([p] + [h_per_layer]*n_hid + [1])

        mom      = fixed_mom      if fixed_mom      is not None else 0.9
        patience = fixed_patience if fixed_patience is not None else 100
        w_init   = fixed_init  if fixed_init  is not None else "normal"
        w_seed    = fixed_wseed    if fixed_wseed    is not None else 0
        n_samples = fixed_nsamples if fixed_nsamples is not None else 1000
        for arch in archs:
            r = run_and_log(eq, arch, lr=lr, max_epochs=max_ep,
                            momentum=mom, patience=patience, seed=data_seed,
                            init=w_init, weight_seed=w_seed, n_samples=n_samples)
            summary_rows.append(r)
            print()

    # Summary table
    print("=" * 64)
    print("SUMMARY")
    print("=" * 64)
    print(f"  {'arch':<22} {'G_init':>8} {'G_net':>8} {'G_mean':>8} {'G_lin':>8} {'G_opt':>8} {'epochs':>7}")
    print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*7}")
    for r in summary_rows:
        a = "[" + "->".join(str(s) for s in r["arch"]) + "]"
        print(f"  Eq{r['eq']} {a:<18} "
              f"{r['G_init']:>8.2f} {r['G_net']:>8.2f} "
              f"{r['G_mean']:>8.2f} {r['G_lin']:>8.2f} {r['G_opt']:>8.2f} "
              f"{r['converged_at']:>7}")
