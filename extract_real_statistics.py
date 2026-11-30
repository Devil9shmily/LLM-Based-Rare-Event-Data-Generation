import argparse
from pathlib import Path
import torch
import numpy as np
import json
import os
from tqdm import tqdm


# ==============================
# Path
# ==============================






parser = argparse.ArgumentParser(description="Historical motion and scale prior statistics")
parser.add_argument('--data-dir', required=True)
parser.add_argument('--output', default='outputs/real_data_prior.json')
parser.add_argument('--splits', nargs='+', default=['train'], choices=['train','val','test'])
args = parser.parse_args()
DATA_ROOT = args.data_dir
SAVE_PATH = args.output
Path(SAVE_PATH).parent.mkdir(parents=True, exist_ok=True)
SETS = [split + '.pt' for split in args.splits]
MAX_NODES = 40


# ==============================
# Load
# ==============================

def load_dataset(path):

    data = torch.load(path, map_location="cpu", weights_only=True)

    print(path)
    print(data.keys())

    return data



# ==============================
# Statistics container
# ==============================

widths = []
heights = []
areas = []

densities = []

distances = []

speeds = []

directions = []



# ==============================
# Process
# ==============================

for file in SETS:


    path = os.path.join(DATA_ROOT,file)

    dataset = torch.load(path, map_location="cpu", weights_only=True)


    # 根据你的pt格式调整
    if isinstance(dataset, dict):

        x = dataset["x"]
        y = dataset["y"]

    else:

        x = dataset.x
        y = dataset.y



    print("======================")
    print(file)
    print(x.shape)


    # x:
    # [samples,T,N,C]

    samples,T,N,C = x.shape



    for i in tqdm(range(samples)):


        traj = x[i]


        # --------------------------
        # use first frame
        # --------------------------

        frame0 = traj[0]


        # remove padding nodes
        valid = frame0[:,0] > 0


        nodes = traj[:,valid,:]


        num_nodes = nodes.shape[1]


        if num_nodes < 2:
            continue



        # ==========================
        # bbox statistics
        # ==========================

        w = nodes[:,:,2].reshape(-1).numpy()

        h = nodes[:,:,3].reshape(-1).numpy()

        area = nodes[:,:,4].reshape(-1).numpy()



        widths.extend(w.tolist())

        heights.extend(h.tolist())

        areas.extend(area.tolist())




        # ==========================
        # density
        # ==========================

        density = num_nodes / MAX_NODES

        densities.append(float(density))





        # ==========================
        # distance distribution
        # ==========================

        cx = nodes[:,:,0]

        cy = nodes[:,:,1]


        # use last frame
        pos = torch.stack(
            [
                cx[-1],
                cy[-1]
            ],
            dim=1
        )


        dist = torch.cdist(
            pos,
            pos
        )


        dist = dist[
            torch.triu(
                torch.ones_like(dist),
                diagonal=1
            )==1
        ]


        distances.extend(
            dist.cpu().numpy().tolist()
        )



        # ==========================
        # motion
        # ==========================


        vx = nodes[:,:,6]

        vy = nodes[:,:,7]


        speed = nodes[:,:,8]


        speeds.extend(
            speed.reshape(-1)
            .numpy()
            .tolist()
        )


        angle = torch.atan2(
            vy,
            vx
        )


        directions.extend(
            angle.reshape(-1)
            .numpy()
            .tolist()
        )



# ==============================
# Convert numpy
# ==============================

def stat(x):

    x=np.array(x)

    return {

        "mean":float(np.mean(x)),
        "std":float(np.std(x)),
        "min":float(np.min(x)),
        "max":float(np.max(x)),
        "p25":float(np.percentile(x,25)),
        "p50":float(np.percentile(x,50)),
        "p75":float(np.percentile(x,75))

    }



# ==============================
# Build prior
# ==============================


prior={


    "bbox":{

        "width":stat(widths),

        "height":stat(heights),

        "area":stat(areas)

    },


    "density":
        stat(densities),



    "distance":
        stat(distances),



    "speed":
        stat(speeds),



    "direction":
        stat(directions)


}



# ==============================
# Save
# ==============================


with open(
    SAVE_PATH,
    "w"
) as f:

    json.dump(
        prior,
        f,
        indent=4
    )


print("======================")
print("Finished")
print(SAVE_PATH)


print(json.dumps(
    prior,
    indent=4
))