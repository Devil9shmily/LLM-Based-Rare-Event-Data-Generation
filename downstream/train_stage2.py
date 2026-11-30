import os
import argparse
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from model import DynamicSTGCN


# ======================================================
# Config
# ======================================================

parser = argparse.ArgumentParser()
parser.add_argument('--real-dir', required=True)
parser.add_argument('--stage1', required=True)
parser.add_argument('--generated-pt', default=None)
parser.add_argument('--gen-num', type=int, default=500)
parser.add_argument('--save-path', default='outputs/stage2.pth')
parser.add_argument('--batch-size', type=int, default=64)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--lr', type=float, default=1e-5)
parser.add_argument('--device', default='cuda')
args = parser.parse_args()
if args.gen_num < 0 or (args.gen_num > 0 and not args.generated_pt):
    parser.error('Provide --generated-pt for positive --gen-num')
DEVICE = args.device
ACC_PATH = args.real_dir
STAGE1_PATH = args.stage1
SAVE_PATH = args.save_path
os.makedirs(os.path.dirname(SAVE_PATH) or '.', exist_ok=True)
BATCH_SIZE = args.batch_size
EPOCHS = args.epochs
LR = args.lr

torch.manual_seed(42)



# ======================================================
# Dataset
# ======================================================

class UAVDataset(Dataset):

    def __init__(
        self,
        x,
        y
    ):

        self.x=x.float()
        self.y=y.long()


    def __len__(self):

        return len(self.y)


    def __getitem__(self,index):

        return (
            self.x[index],
            self.y[index]
        )

def build_dataset(split):


    data = torch.load(
        os.path.join(
            ACC_PATH,
            split + ".pt"
        ),
        map_location="cpu"
    )


    x = data["x"]
    y = data["y"]



    # ==================================================
    # Validation:
    # keep original distribution
    # no oversampling
    # no negative subsampling
    # no GPT data
    # ==================================================

    if split != "train":

        print("================")
        print(split)

        print(
            "samples:",
            len(y)
        )

        print(
            "positive:",
            int((y == 1).sum())
        )

        print(
            "negative:",
            int((y == 0).sum())
        )

        print(
            "positive ratio:",
            float((y == 1).sum()) / len(y)
        )

        print("================")


        return UAVDataset(
            x,
            y
        )



    # ==================================================
    # Train
    # ==================================================

    pos_idx = torch.where(
        y == 1
    )[0]


    neg_idx = torch.where(
        y == 0
    )[0]



    # ==================================================
    # real accident positives
    # ==================================================

    pos_x = x[pos_idx]

    pos_y = y[pos_idx]


    real_pos_num = len(pos_y)


    print(
        "original real positive:",
        real_pos_num
    )



    # ==================================================
    # original positive oversampling x2
    # ==================================================

    pos_x = pos_x.repeat(
        (2, 1, 1, 1)
    )


    pos_y = pos_y.repeat(
        2
    )



    # ==================================================
    # add GPT-generated positives
    # ==================================================

    GEN_PATH = args.generated_pt
    GEN_NUM = args.gen_num

    if GEN_NUM > 0:

        gen_data = torch.load(
            GEN_PATH,
            map_location="cpu"
        )


        gen_x = gen_data["x"]

        gen_y = gen_data["y"]



        # safety check

        assert gen_x.ndim == 4

        assert gen_x.shape[1:] == x.shape[1:]

        assert torch.all(
            gen_y == 1
        )



        if GEN_NUM > len(gen_y):

            raise ValueError(
                f"GEN_NUM={GEN_NUM}, "
                f"but generated dataset only "
                f"contains {len(gen_y)} samples."
            )



        # ==================================================
        # reproducible random subset
        # ==================================================

        generator = torch.Generator()

        generator.manual_seed(
            42
        )


        gen_idx = torch.randperm(
            len(gen_y),
            generator=generator
        )[:GEN_NUM]


        gen_x = gen_x[
            gen_idx
        ]


        gen_y = gen_y[
            gen_idx
        ]



        # ==================================================
        # merge GPT positives
        # ==================================================

        pos_x = torch.cat(
            [
                pos_x,
                gen_x
            ],
            dim=0
        )


        pos_y = torch.cat(
            [
                pos_y,
                gen_y
            ],
            dim=0
        )


        print(
            "GPT positive added:",
            len(gen_y)
        )



    # ==================================================
    # negative sampling
    #
    # keep original strategy:
    # positive : negative = 1 : 2
    # ==================================================

    neg_num = min(
        len(neg_idx),
        len(pos_y) * 2
    )



    selected = torch.randperm(
        len(neg_idx)
    )[:neg_num]



    neg_x = x[
        neg_idx[selected]
    ]


    neg_y = y[
        neg_idx[selected]
    ]



    # ==================================================
    # merge
    # ==================================================

    x = torch.cat(
        [
            pos_x,
            neg_x
        ],
        dim=0
    )


    y = torch.cat(
        [
            pos_y,
            neg_y
        ],
        dim=0
    )



    # ==================================================
    # shuffle
    # ==================================================

    idx = torch.randperm(
        len(y)
    )


    x = x[idx]

    y = y[idx]



    # ==================================================
    # print
    # ==================================================

    print("================")
    print(split)

    print(
        "samples:",
        len(y)
    )

    print(
        "positive:",
        int((y == 1).sum())
    )

    print(
        "negative:",
        int((y == 0).sum())
    )

    print(
        "GPT samples:",
        GEN_NUM
    )

    print(
        "positive ratio:",
        float((y == 1).sum()) / len(y)
    )

    print("================")



    return UAVDataset(
        x,
        y
    )

# ======================================================
# Evaluation
# ======================================================


def evaluate(model,loader):


    model.eval()


    preds=[]
    labels=[]
    scores=[]


    with torch.no_grad():


        for x,y in loader:


            x=x.to(DEVICE)


            out=model(x)



            prob=torch.softmax(
                out,
                dim=1
            )[:,1]


            pred=torch.argmax(
                out,
                dim=1
            )


            preds.extend(
                pred.cpu().numpy()
            )

            labels.extend(
                y.numpy()
            )

            scores.extend(
                prob.cpu().numpy()
            )



    acc=accuracy_score(
        labels,
        preds
    )


    pre=precision_score(
        labels,
        preds,
        zero_division=0
    )


    rec=recall_score(
        labels,
        preds,
        zero_division=0
    )


    f1=f1_score(
        labels,
        preds,
        zero_division=0
    )


    auc=roc_auc_score(
        labels,
        scores
    )


    # print(
    #     "Confusion:"
    # )

    # print(
    #     confusion_matrix(
    #         labels,
    #         preds
    #     )
    # )


    return acc,pre,rec,f1,auc



# ======================================================
# Data
# ======================================================


train_set=build_dataset(
    "train"
)


val_set=build_dataset(
    "val"
)



train_loader=DataLoader(
    train_set,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4
)


val_loader=DataLoader(
    val_set,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4
)



# ======================================================
# Model
# ======================================================


model=DynamicSTGCN(
    input_dim=11,
    num_classes=2
).to(DEVICE)



# load stage1

state=torch.load(
    STAGE1_PATH,
    map_location="cpu"
)


model.load_state_dict(
    state
)


print(
    "Stage1 loaded"
)



# ======================================================
# Freeze block1
# ======================================================


for p in model.block1.parameters():

    p.requires_grad=False



for p in model.block2.parameters():

    p.requires_grad=True


for p in model.block3.parameters():

    p.requires_grad=True


for p in model.classifier.parameters():

    p.requires_grad=True




# ======================================================
# Optimizer
# ======================================================


optimizer=torch.optim.AdamW(
    filter(
        lambda p:p.requires_grad,
        model.parameters()
    ),
    lr=LR,
    weight_decay=1e-5
)



criterion=nn.CrossEntropyLoss()



best_f1=0



# ======================================================
# Train
# ======================================================


for epoch in range(
    1,
    EPOCHS+1
):


    model.train()


    total_loss=0



    for x,y in train_loader:


        x=x.to(DEVICE)

        y=y.to(DEVICE)



        out=model(x)



        loss=criterion(
            out,
            y
        )


        optimizer.zero_grad()

        loss.backward()

        optimizer.step()



        total_loss+=loss.item()



    acc,pre,rec,f1,auc=evaluate(
        model,
        val_loader
    )



    print(f"""Epoch [{epoch}/{EPOCHS}] Loss:{total_loss/len(train_loader):.4f} Val:Acc {acc:.4f}  Pre {pre:.4f}  Recall {rec:.4f}  F1 {f1:.4f}  AUC {auc:.4f}""")


    if f1>best_f1:

        best_f1=f1

        torch.save(
            model.state_dict(),
            SAVE_PATH
        )

        print(
            ">>> Save best"
        )

print(
    "Finished"
)