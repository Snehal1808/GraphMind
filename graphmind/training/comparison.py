import json, random, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score,precision_score,recall_score,accuracy_score,mean_absolute_error,mean_squared_error,r2_score

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def make_model(name,atom_dim,cfg,task):
    if name.lower()=="gcn":
        from graphmind.models.gcn import GCNGraphPredictor
        cls=GCNGraphPredictor
    elif name.lower()=="graphsage":
        from graphmind.models.graphsage import GraphSAGEGraphPredictor
        cls=GraphSAGEGraphPredictor
    elif name.lower()=="gat":
        from graphmind.models.gat import GATGraphPredictor
        cls=GATGraphPredictor
    elif name.lower()=="gin":
        from graphmind.models.gin import GINGraphPredictor
        cls=GINGraphPredictor
    elif name.lower()=="mpnn":
        from graphmind.models.mpnn import MPNNGraphPredictor
        cls=MPNNGraphPredictor
    else: raise ValueError(f"Unsupported model: {name}")
    kwargs={"atom_dim":atom_dim,"hidden_dim":cfg["hidden_dim"],"num_layers":cfg["num_layers"],"dropout":cfg["dropout"],"task":task,"pooling":cfg["pooling"]}\n    if name.lower()=="mpnn":\n        kwargs["edge_dim"]=int(getattr(cfg,"get")("edge_dim",14))\n    return cls(**kwargs)

@torch.no_grad()
def evaluate(model,loader,device,task):
    model.eval(); ys=[]; ps=[]
    for batch in loader:
        batch=batch.to(device); ps.extend(model(batch).cpu().numpy().tolist()); ys.extend(batch.y.view(-1).cpu().numpy().tolist())
    y,p=np.asarray(ys,float),np.asarray(ps,float)
    if task=="classification":
        prob=1/(1+np.exp(-np.clip(p,-40,40))); pred=(prob>=.5).astype(int)
        m={"roc_auc":float(roc_auc_score(y,prob)) if len(np.unique(y))>1 else None,"pr_auc":float(average_precision_score(y,prob)) if len(np.unique(y))>1 else None,"f1":float(f1_score(y,pred,zero_division=0)),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"accuracy":float(accuracy_score(y,pred))}
    else: m={"mae":float(mean_absolute_error(y,p)),"rmse":float(np.sqrt(mean_squared_error(y,p))),"r2":float(r2_score(y,p)) if len(y)>1 else None}
    return m,y,p

def train_compare(model_name,dataset_name,task,data_root,output_root,cfg,device):
    seed_everything(cfg["seed"]); data_root=Path(data_root); output_root=Path(output_root)
    splits={s:torch.load(data_root/f"{dataset_name.lower()}_{s}.pt",map_location="cpu",weights_only=False) for s in ("train","val","test")}
    loaders={s:DataLoader(v,batch_size=cfg["batch_size"],shuffle=(s=="train")) for s,v in splits.items()}
    model=make_model(model_name,int(splits["train"][0].x.shape[1]),cfg,task).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    criterion=nn.BCEWithLogitsLoss() if task=="classification" else nn.MSELoss()
    best=float("inf"); best_state=None; best_epoch=0; history=[]; started=time.time()
    for epoch in range(1,cfg["epochs"]+1):
        model.train(); losses=[]
        for batch in loaders["train"]:
            batch=batch.to(device); optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(batch),batch.y.view(-1).float())
            if not torch.isfinite(loss): continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.0); optimizer.step(); losses.append(float(loss.detach().cpu()))
        vm,_,_=evaluate(model,loaders["val"],device,task)
        objective=1-(vm["roc_auc"] or 0.0) if task=="classification" else vm["rmse"]
        history.append({"epoch":epoch,"train_loss":float(np.mean(losses)) if losses else None,"val_metrics":vm,"val_objective":float(objective)})
        if objective<best:
            best,best_epoch=objective,epoch; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch==1 or epoch%5==0: print(f"{model_name}/{dataset_name} epoch {epoch}: loss={history[-1]['train_loss']:.4f}; val={vm}")
    if best_state is None: raise RuntimeError("No valid checkpoint produced")
    model.load_state_dict(best_state); tm,y,p=evaluate(model,loaders["test"],device,task)
    out=output_root/model_name.lower()/dataset_name.lower(); out.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"atom_dim":int(splits["train"][0].x.shape[1]),"hidden_dim":cfg["hidden_dim"],"num_layers":cfg["num_layers"],"dropout":cfg["dropout"],"task":task,"pooling":cfg["pooling"],"dataset":dataset_name,"model_name":model_name,"best_epoch":best_epoch,"seed":cfg["seed"],"config":cfg},out/f"best_{model_name.lower()}.pt")
    result={"model":model_name,"dataset":dataset_name,"task":task,"seed":cfg["seed"],"best_epoch":best_epoch,"best_validation_objective":float(best),"test_metrics":tm,"training_seconds":round(time.time()-started,2),"history":history}
    (out/"metrics.json").write_text(json.dumps(result,indent=2)); np.savez_compressed(out/"test_predictions.npz",y_true=y,raw_predictions=p)
    return result
