"""Model fitting used by the confirmatory runs. Every model takes a seed; nothing ever sees the test fold."""
import numpy as np
from sklearn.model_selection import train_test_split


def fit_predict(model, X, y, tr, te, seed=0, threads=16, mlp_epochs=60, mlp_patience=8, clip=True, et_max_train=100000):
    if model == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor as HGB
        m = HGB(max_iter=400, learning_rate=0.1, early_stopping=True, n_iter_no_change=20, validation_fraction=0.1,
                random_state=seed).fit(X[tr], y[tr])
        return m.predict(X[te]), int(m.n_iter_)
    a, v = train_test_split(tr, test_size=0.1, random_state=seed)
    if model == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.05, num_leaves=63, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              n_jobs=threads, random_state=seed, verbose=-1)
        m.fit(X[a], y[a], eval_set=[(X[v], y[v])], callbacks=[lgb.early_stopping(100, verbose=False)])
        return m.predict(X[te]), int(m.best_iteration_ or 0)
    if model == "xgb":
        import xgboost as xgb
        m = xgb.XGBRegressor(n_estimators=3000, learning_rate=0.05, max_depth=8, min_child_weight=5, subsample=0.8,
                             colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", n_jobs=threads,
                             early_stopping_rounds=100, eval_metric="rmse", random_state=seed)
        m.fit(X[a], y[a], eval_set=[(X[v], y[v])], verbose=False)
        return m.predict(X[te]), int(m.best_iteration)
    if model in ("et", "rf"):
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
        Xr = np.nan_to_num(X, nan=-1.0)
        trs = tr
        if model == "et" and len(tr) > et_max_train:
            trs = np.sort(np.random.default_rng(seed).choice(tr, et_max_train, replace=False))
        M = (ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.5, n_jobs=threads, random_state=seed)
             if model == "et" else
             RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.33, max_samples=0.5,
                                   n_jobs=threads, random_state=seed))
        return M.fit(Xr[trs], y[trs]).predict(Xr[te]), 0
    if model == "mlp":
        return mlp(X, y, a, v, te, seed, mlp_epochs, mlp_patience, clip)
    raise ValueError(model)


def mlp(X, y, a, v, te, seed, epochs, patience, clip, batch=1024):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if clip:   # input limits: every input clipped to its training range (NaN stays NaN)
        X = np.clip(X, np.nanmin(X[a], 0), np.nanmax(X[a], 0))
    mu, sd = np.nanmean(X[a], 0), np.nanstd(X[a], 0)
    sd[~np.isfinite(sd) | (sd < 1e-12)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    Z = np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    ym, ys = y[a].mean(), y[a].std() + 1e-12
    T = lambda idx: (torch.tensor(Z[idx], device=dev), torch.tensor(((y[idx] - ym) / ys).astype(np.float32), device=dev))
    (xa, ya), (xv, yv) = T(a), T(v)
    xt = torch.tensor(Z[te], device=dev)
    net = nn.Sequential(nn.Linear(Z.shape[1], 512), nn.SiLU(), nn.Dropout(0.1), nn.Linear(512, 256), nn.SiLU(),
                        nn.Dropout(0.1), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    best, state, bad, ep = np.inf, None, 0, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xa), device=dev)
        for k in range(0, len(xa), batch):
            idx = perm[k:k + batch]
            loss = nn.functional.mse_loss(net(xa[idx]).squeeze(1), ya[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(nn.functional.mse_loss(net(xv).squeeze(1), yv))
        sched.step(vl)
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        p = torch.cat([net(xt[k:k + 65536]).squeeze(1) for k in range(0, len(xt), 65536)]).cpu().numpy()
    return p * ys + ym, ep + 1
