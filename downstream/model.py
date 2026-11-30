import torch
import torch.nn as nn
import torch.nn.functional as F



# ============================================================
# Dynamic Graph Generator
# ============================================================

class DynamicGraphGenerator(nn.Module):

    def __init__(
        self,
        alpha=0.5,
        beta=0.5,
        sigma_d=1.0,
        sigma_v=1.0
    ):
        super().__init__()

        self.alpha = alpha
        self.beta = beta

        self.sigma_d = sigma_d
        self.sigma_v = sigma_v



    def forward(self, x):
        """
        x:
        [B,T,N,11]

        return:
        A:
        [B,T,N,N]
        """


        # -------------------------
        # position relation
        # feature:
        # 0 cx
        # 1 cy
        # -------------------------

        pos = x[:, :, :, 0:2]

        # [B,T,N,N]
        distance = torch.cdist(
            pos,
            pos
        )


        spatial_adj = torch.exp(
            -distance / self.sigma_d
        )


        # -------------------------
        # velocity relation
        #
        # 6 vx
        # 7 vy
        # -------------------------

        vel = x[:, :, :, 6:8]


        speed = torch.norm(
            vel,
            dim=-1
        )


        # [B,T,N,1]
        speed_i = speed.unsqueeze(-1)

        # [B,T,1,N]
        speed_j = speed.unsqueeze(-2)


        speed_diff = torch.abs(
            speed_i - speed_j
        )


        motion_adj = torch.exp(
            -speed_diff / self.sigma_v
        )


        # -------------------------
        # fusion
        # -------------------------

        A = (
            self.alpha * spatial_adj
            +
            self.beta * motion_adj
        )


        # self-loop
        eye = torch.eye(
            A.size(-1),
            device=A.device
        )

        A = A + eye


        # -------------------------
        # normalize graph
        # D^-1 A
        # -------------------------

        degree = A.sum(
            dim=-1,
            keepdim=True
        )


        A = A / (
            degree + 1e-6
        )


        return A





# ============================================================
# Temporal Convolution
# ============================================================

class TemporalConv(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3
    ):

        super().__init__()


        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size,1),
            padding=(kernel_size//2,0)
        )


        self.bn = nn.BatchNorm2d(
            out_channels
        )


    def forward(self,x):

        x=self.conv(x)

        x=self.bn(x)

        return F.relu(x)





# ============================================================
# Graph Convolution
# ============================================================

class GraphConv(nn.Module):


    def __init__(
        self,
        in_channels,
        out_channels
    ):

        super().__init__()


        self.fc = nn.Linear(
            in_channels,
            out_channels
        )



    def forward(
        self,
        x,
        A
    ):

        """
        x:
        [B,C,T,N]


        A:
        [B,T,N,N]
        """


        # B,T,N,C

        x=x.permute(
            0,
            2,
            3,
            1
        )


        # graph aggregation

        x=torch.einsum(
            "btij,btjc->btic",
            A,
            x
        )


        x=self.fc(x)


        # B,C,T,N

        x=x.permute(
            0,
            3,
            1,
            2
        )


        return F.relu(x)





# ============================================================
# Temporal Attention
# ============================================================

class TemporalAttention(nn.Module):


    def __init__(
        self,
        channels
    ):

        super().__init__()


        self.fc=nn.Linear(
            channels,
            1
        )


    def forward(self,x):

        """
        x:
        B,C,T,N
        """


        # node average

        x=x.mean(
            dim=3
        )


        # B,T,C

        x=x.permute(
            0,
            2,
            1
        )


        attention=self.fc(x)


        attention=torch.softmax(
            attention,
            dim=1
        )


        # B,1,T

        attention=attention.permute(
            0,
            2,
            1
        )


        return attention





# ============================================================
# Spatial Attention
# ============================================================

class SpatialAttention(nn.Module):


    def __init__(
        self,
        channels
    ):

        super().__init__()


        self.fc=nn.Linear(
            channels,
            1
        )



    def forward(self,x):

        """
        x:
        B,C,T,N
        """


        # temporal average

        x=x.mean(
            dim=2
        )


        # B,N,C

        x=x.permute(
            0,
            2,
            1
        )


        attention=self.fc(x)


        attention=torch.softmax(
            attention,
            dim=1
        )


        # B,1,N

        attention=attention.permute(
            0,
            2,
            1
        )


        return attention





# ============================================================
# ST Block
# ============================================================

class STBlock(nn.Module):


    def __init__(
        self,
        in_channels,
        out_channels,
        temporal_attention=False,
        spatial_attention=False
    ):

        super().__init__()


        self.use_ta = temporal_attention

        self.use_sa = spatial_attention


        self.temporal1 = TemporalConv(
            in_channels,
            out_channels
        )


        self.graph = GraphConv(
            out_channels,
            out_channels
        )


        self.temporal2 = TemporalConv(
            out_channels,
            out_channels
        )


        if self.use_ta:

            self.ta = TemporalAttention(
                out_channels
            )


        if self.use_sa:

            self.sa = SpatialAttention(
                out_channels
            )




    def forward(
        self,
        x,
        A
    ):


        x=self.temporal1(x)


        x=self.graph(
            x,
            A
        )


        if self.use_ta:

            att=self.ta(x)

            x=x*att.unsqueeze(-1)



        if self.use_sa:

            att=self.sa(x)

            x=x*att.unsqueeze(2)



        x=self.temporal2(x)


        return x





# ============================================================
# Final Dynamic STGCN
# ============================================================

class DynamicSTGCN(nn.Module):


    def __init__(
        self,
        input_dim=11,
        num_classes=2
    ):

        super().__init__()



        # dynamic graph

        self.graph_generator = DynamicGraphGenerator()



        # three ST blocks

        self.block1 = STBlock(
            input_dim,
            32,
            temporal_attention=True,
            spatial_attention=False
        )


        self.block2 = STBlock(
            32,
            64,
            temporal_attention=False,
            spatial_attention=True
        )


        self.block3 = STBlock(
            64,
            128,
            temporal_attention=True,
            spatial_attention=True
        )



        self.pool = nn.AdaptiveAvgPool2d(
            (1,1)
        )


        self.classifier = nn.Linear(
            128,
            num_classes
        )



    def forward(self,x,return_feature=False):


        A=self.graph_generator(
            x
        )


        x=x.permute(
            0,
            3,
            1,
            2
        )


        x=self.block1(
            x,
            A
        )


        x=self.block2(
            x,
            A
        )


        x=self.block3(
            x,
            A
        )


        x=self.pool(x)


        feature=x.flatten(1)


        out=self.classifier(
            feature
        )


        if return_feature:

            return out,feature


        return out