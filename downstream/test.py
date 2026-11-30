"""Release evaluation entry point; not the original historical test script."""
import argparse
import json
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from model import DynamicSTGCN

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test-pt', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=64)
    a = p.parse_args()
    data = torch.load(a.test_pt, map_location='cpu', weights_only=True)
    model = DynamicSTGCN().to(a.device)
    model.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=True))
    model.eval()
    ys, preds, scores = [], [], []
    with torch.no_grad():
        for x,y in DataLoader(TensorDataset(data['x'].float(), data['y'].long()), batch_size=a.batch_size):
            out = model(x.to(a.device))
            ys.extend(y.tolist())
            preds.extend(out.argmax(1).cpu().tolist())
            scores.extend(out.softmax(1)[:,1].cpu().tolist())
    print(json.dumps(dict(accuracy=accuracy_score(ys,preds), precision=precision_score(ys,preds,zero_division=0), recall=recall_score(ys,preds,zero_division=0), f1=f1_score(ys,preds,zero_division=0), auc=roc_auc_score(ys,scores) if len(set(ys))>1 else None, confusion_matrix=confusion_matrix(ys,preds,labels=[0,1]).tolist()), indent=2))

if __name__ == '__main__':
    main()
