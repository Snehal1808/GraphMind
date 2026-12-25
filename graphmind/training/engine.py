import json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, precision_score,
                             recall_score, accuracy_score, mean_absolute_error,
                             mean_squared_error, r2_score)

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def evaluate(model, loader, device, task):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            preds.extend(model(batch).cpu().numpy().tolist())
            ys.extend(batch.y.view(-1).cpu().numpy().tolist())
    y, p = np.asarray(ys, float), np.asarray(preds, float)
    if task == "classification":
        prob = 1 / (1 + np.exp(-np.clip(p, -40, 40)))
        pred = (prob >= 0.5).astype(int)
        metrics = {
            "roc_auc": float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else None,
            "pr_auc": float(average_precision_score(y, prob)) if len(np.unique(y)) > 1 else None,
            "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "accuracy": float(accuracy_score(y, pred)),
        }
    else:
        metrics = {"mae": float(mean_absolute_error(y, p)),
                   "rmse": float(np.sqrt(mean_squared_error(y, p))),
                   "r2": float(r2_score(y, p)) if len(y) > 1 else None}
    return metrics, y, p

def train_one(name, task, data_root, output_root, cfg, device):
    from graphmind.models import GCNGraphPredictor
    seed_everything(cfg["seed"])
    data_root, out = Path(data_root), Path(output_root) / name.lower()
    out.mkdir(parents=True, exist_ok=True)
    splits = {s: torch.load(data_root / f"{name.lower()}_{s}.pt",
                            map_location="cpu", weights_only=False)
              for s in ("train", "val", "test")}
    loaders = {s: DataLoader(v, batch_size=cfg["batch_size"], shuffle=(s == "train"))
               for s, v in splits.items()}
    model = GCNGraphPredictor(int(splits["train"][0].x.shape[1]), cfg["hidden_dim"],
                              cfg["num_layers"], cfg["dropout"], task, cfg["pooling"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    criterion = nn.BCEWithLogitsLoss() if task == "classification" else nn.MSELoss()
    best, best_state, best_epoch, history = float("inf"), None, 0, []
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train(); losses = []
        for batch in loaders["train"]:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = criterion(logits, batch.y.view(-1).float())
            if not torch.isfinite(loss): continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_metrics, _, _ = evaluate(model, loaders["val"], device, task)
        objective = (1 - (val_metrics["roc_auc"] or 0)) if task == "classification" else val_metrics["rmse"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else None,
                        "val_metrics": val_metrics})
        if objective < best:
            best, best_epoch = objective, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f"{name} epoch {epoch}/{cfg['epochs']} loss={history[-1]['train_loss']} validation={val_metrics}")
    if best_state is None: raise RuntimeError(f"No checkpoint produced for {name}")
    model.load_state_dict(best_state)
    test_metrics, y_test, raw = evaluate(model, loaders["test"], device, task)
    torch.save({"state_dict": model.state_dict(), "atom_dim": int(splits["train"][0].x.shape[1]),
                "hidden_dim": cfg["hidden_dim"], "num_layers": cfg["num_layers"],
                "dropout": cfg["dropout"], "task": task, "pooling": cfg["pooling"],
                "dataset": name, "best_epoch": best_epoch, "seed": cfg["seed"], "config": cfg},
               out / "best_gcn.pt")
    result = {"dataset": name, "task": task, "seed": cfg["seed"], "best_epoch": best_epoch,
              "best_validation_objective": float(best), "test_metrics": test_metrics,
              "training_seconds": round(time.time()-start, 2), "history": history}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / "test_predictions.npz", y_true=y_test, raw_predictions=raw)
    return result
