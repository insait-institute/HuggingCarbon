from dataclasses import dataclass, field
from typing import Dict, Tuple

@dataclass
class ViTConfig:
    H: int = 224            # input height
    W: int = 224            # input width
    P: int = 16             # patch size
    C: int = 3              # input channels
    d: int = 768            # hidden dim
    L: int = 12             # number of transformer blocks
    r: int = 4              # MLP expansion ratio
    I: int = 2.32e9         # number of training images in each epoch
    E: int = 1              # number of training epochs
    include_cls_head: bool = False  # whether to include final linear cls head (d->num_classes)
    num_classes: int = 1000
    is_clip: bool = False   # whether clip or vit

@dataclass
class LVMConfig:
    N: int  # number of parameters
    D: int  # number of tokens

@dataclass
class CNNConfig:
    S: int  # single step MACs
    I: int  # number of training images in each epoch

@dataclass
class GPUConfig:
    N: int      # number of GPUs
    P: int      # peak computing power of 1 GPU/s
    T: int      # number of training hours
    r: float    # effective rate

@dataclass
class DiffusionConfig:
    H: int = 512            # input height
    T: int = 77             # text len
    K: int = 3              # kernel size of convs
    boc: list = field(default_factory=list)     # block_out_channels
    dbt: list = field(default_factory=list)     # down_block_types
    ubt: list = field(default_factory=list)     # up_block_types
    lpb: int = 2            # layers_per_block or num_res_blocks
    cad: int = 768          # cross_attention_dim
    ic: int = 4             # in_channels
    oc: int = 4             # out_channels
    I: int = 2.32e9         # number of training images in each epoch
    E: int = 1              # number of training epochs

@dataclass
class DiTConfig:
    H: int = 512            # input height
    T: int = 77             # text len
    r: int = 4              # mlp_ratio
    nah: int = 16           # num_attention_heads
    hd: int = 72            # attention_head_dim
    L: int = 28             # num_layers
    P: int = 2              # patch_size
    ic: int = 4             # in_channels
    oc: int = 8             # out_channels, default as in_channels
    ss: int = 64            # sample_size, default as H // 8
    dx: int = 0             # cross_attention_dim
    I: int = 2.32e9         # number of training images in each epoch
    E: int = 1              # number of training epochs

def vit_token_count(H: int, W: int, P: int) -> int:
    """Number of tokens including 1 [CLS] token."""
    return (H // P) * (W // P) + 1

def patch_embed_macs(cfg: ViTConfig) -> int:
    """Conv2d with kernel=stride=P equals linear per patch: MACs = H*W*C*d."""
    return cfg.H * cfg.W * cfg.C * cfg.d

def block_macs_per_layer(N: int, d: int, r: int) -> Dict[str, int]:
    """
    MACs for one encoder block (pre-norm, MHSA + MLP), ignoring LayerNorm/Softmax/bias.
    Formulas (MACs):
      QKV projections:       3*N*d^2
      Attention scores:      N^2*d        (QK^T)
      Attention weighted V:  N^2*d        (Attn @ V)
      Output projection:     N*d^2
      MLP:                   2*N*r*d^2
    """
    d2 = d * d
    qkv      = 3 * N * d2
    qkT      = N * N * d
    attn_v   = N * N * d
    out_proj = N * d2
    mlp      = 2 * N * r * d2
    return {
        "QKV": qkv,
        "QK^T": qkT,
        "Attn@V": attn_v,
        "OutProj": out_proj,
        "MLP": mlp,
    }

def cls_head_macs(d: int, num_classes: int) -> int:
    """Linear head from d to num_classes, applied to CLS only ≈ d*num_classes MACs."""
    return d * num_classes

def summarize(cfg: ViTConfig) -> Tuple[Dict[str, int], Dict[str, float]]:
    N = vit_token_count(cfg.H, cfg.W, cfg.P)
    per_layer = block_macs_per_layer(N, cfg.d, cfg.r)

    macs_patch = patch_embed_macs(cfg)
    macs_blocks = {k: v * cfg.L for k, v in per_layer.items()}
    total_macs = macs_patch + sum(macs_blocks.values())

    macs_cls = 0
    if cfg.include_cls_head:
        macs_cls = cls_head_macs(cfg.d, cfg.num_classes)
        total_macs += macs_cls

    # percent breakdown
    parts = {"PatchEmbed": macs_patch, **macs_blocks}
    if cfg.include_cls_head:
        parts["ClsHead"] = macs_cls

    perc = {k: (v / total_macs * 100.0) for k, v in parts.items()}
    return parts, perc

def humanize(n: float, unit: str = "MACs") -> str:
    # Convert to Giga unit by default for readability
    if n >= 1e30:
        return (n, f"{n/1e30:.3f} Q{unit}")
    if n >= 1e27:
        return (n, f"{n/1e27:.3f} R{unit}")
    if n >= 1e24:
        return (n, f"{n/1e24:.3f} Y{unit}")
    if n >= 1e21:
        return (n, f"{n/1e21:.3f} Z{unit}")
    if n >= 1e18:
        return (n, f"{n/1e18:.3f} E{unit}")
    if n >= 1e15:
        return (n, f"{n/1e15:.3f} P{unit}")
    if n >= 1e12:
        return (n, f"{n/1e12:.3f} T{unit}")
    if n >= 1e9:
        return (n, f"{n/1e9:.3f} G{unit}")
    if n >= 1e6:
        return (n, f"{n/1e6:.3f} M{unit}")
    if n >= 1e3:
        return (n, f"{n/1e3:.3f} K{unit}")
    return (n, f"{n:.0f} {unit}")

def get_report(cfg: ViTConfig, name):
    ans = None
    if cfg.__class__ == ViTConfig:
        parts, perc = summarize(cfg)
        total_macs = sum(parts.values())
        total_flops = total_macs * 2
        # print("ViT Complexity Report (MACs vs FLOPs)")
        # print("-" * 60)
        # print(f"Input: {cfg.H}x{cfg.W}x{cfg.C}, Patch={cfg.P}, Tokens (incl CLS) = {vit_token_count(cfg.H, cfg.W, cfg.P)}")
        # print(f"d={cfg.d}, Layers={cfg.L}, MLP ratio r={cfg.r}")
        # if cfg.include_cls_head:
        #     print(f"Including CLS head: d->{cfg.num_classes}")
        # print("-" * 60)
        # for k in ["PatchEmbed", "QKV", "QK^T", "Attn@V", "OutProj", "MLP", "ClsHead"]:
        #     if k in parts:
        #         print(f"{k:10s}: {humanize(parts[k])}  |  {perc[k]:6.2f}%")
        # print("-" * 60)
        # print(f"1 step forward: {humanize(total_macs)}  ~  {humanize(total_flops, 'FLOPs')}")
        # print(f"Each Epoch: {humanize(cfg.I * 3 * total_flops, 'FLOPs')}")   # 1 training step = 3 forward steps
        if cfg.is_clip:
            ans = humanize(1.1 * cfg.E * cfg.I * 3 * total_flops, 'FLOPs')
        else:
            ans = humanize(cfg.E * cfg.I * 3 * total_flops, 'FLOPs')
    elif cfg.__class__ == LVMConfig:
        ans = humanize(6 * cfg.N * cfg.D, 'FLOPs')
    elif cfg.__class__ == CNNConfig:
        ans = humanize(6 * cfg.S * cfg.I, 'FLOPs')
    elif cfg.__class__ == GPUConfig:
        ans = humanize(cfg.N * cfg.P * 3600 * cfg.T * cfg.r, 'FLOPs')
    elif cfg.__class__ == DiffusionConfig:
        H = cfg.H
        T = cfg.T
        K = cfg.K
        block_out_channels = cfg.boc
        down_block_types = cfg.dbt
        up_block_types = cfg.ubt
        layers_per_block = cfg.lpb
        cross_attention_dim = cfg.cad
        in_channels = cfg.ic
        out_channels = cfg.oc
        # 潜空间大小 L = S/8
        L = H // 8
        k2 = K ** 2
        flops_conv = 0
        flops_sa = 0
        flops_ca = 0
        # ---------- Down blocks ----------
        H, W = L, L
        for i, (C, block_type) in enumerate(zip(block_out_channels, down_block_types)):
            for _ in range(layers_per_block):
                # Conv
                flops_conv += 2 * H * W * C * C * k2
                if "Attn" in block_type:
                    N = H * W
                    # Self-Attention
                    flops_sa += 4 * N * C * C + 2 * (N**2) * C
                    # Cross-Attention
                    flops_ca += 2 * N * C * C + 2 * N * T * C
            if i < len(block_out_channels) - 1:  # 下采样
                H //= 2
                W //= 2
        # ---------- Mid block ----------
        C_mid = block_out_channels[-1]
        N_mid = H * W
        flops_conv += 2 * H * W * C_mid * C_mid * k2
        # Self-Attn
        flops_sa += 4 * N_mid * C_mid * C_mid + 2 * (N_mid**2) * C_mid
        # Cross-Attn
        flops_ca += 2 * N_mid * C_mid * C_mid + 2 * N_mid * T * C_mid
        # ---------- Up blocks ----------
        for i, (C, block_type) in enumerate(zip(block_out_channels[::-1], up_block_types[::-1])):
            for _ in range(layers_per_block):
                flops_conv += 2 * H * W * C * C * k2
                if "Attn" in block_type:
                    N = H * W
                    # Self-Attn
                    flops_sa += 4 * N * C * C + 2 * (N**2) * C
                    # Cross-Attn
                    flops_ca += 2 * N * C * C + 2 * N * T * C
            if i < len(block_out_channels) - 1:  # 上采样
                H *= 2
                W *= 2
        # ---------- Output projection ----------
        flops_conv += 2 * L * L * block_out_channels[0] * out_channels * k2
        # ---------- 汇总 ----------
        total_macs = flops_conv + flops_sa + flops_ca
        total_flops = total_macs * 2
        ans = humanize(cfg.E * cfg.I * 3 * total_flops, 'FLOPs')
    elif cfg.__class__ == DiTConfig:
        H = cfg.H   # 256
        T = cfg.T   # 77
        r = cfg.r   # mlp_ratio, 4
        nah = cfg.nah   # num_attention_heads
        hd = cfg.hd     # attention_head_dim
        L = cfg.L   # num_layers
        P = cfg.P   # patch_size
        ic = cfg.ic # in_channels, 4
        oc = cfg.oc # out_channels, ic
        ss = cfg.ss # sample_size, H//8
        dx = cfg.dx # cross_attention_dim, None

        d = nah * hd
        N = (ss // P) ** 2
        # Patch Embedding / Unembedding
        F_embed = 2 * (ss**2) * ic * d
        F_out = 2 * (ss**2) * d * oc
        # Self-Attention
        F_sa = 4 * N * (d**2) + 2 * (N**2) * d
        # Cross-Attention
        F_ca = 0
        if dx:
            F_ca = 2 * N * (d**2) + 2 * T * dx * d + 2 * N * T * d
        # MLP
        F_mlp = 2 * r * N * (d**2)
        F_block = F_sa + F_ca + F_mlp
        total_macs = F_embed + L * F_block + F_out
        total_flops = total_macs * 2
        ans = humanize(cfg.E * cfg.I * 3 * total_flops, 'FLOPs')
    return ans

if __name__ == "__main__":
    ' --- K  M  G/B  T  P  E  Z  Y  R  Q'
    ' --- 3  6   9  12  15 18 21 24 27 30'

    print(' ------ ')
    cfg = LVMConfig(N=72e9, D=18e12)
    get_report(cfg, name='Qwen/Qwen2.5-VL-72B-Instruct')

    print(' ------ ')
    cfg = LVMConfig(N=32e9, D=18e12)
    get_report(cfg, name='Qwen/Qwen2.5-VL-32B-Instruct')

    print(' ------ ')
    cfg = LVMConfig(N=17e9, D=40e12)
    get_report(cfg, name='meta-llama/Llama-4-Scout-17B-16E-Instruct')

    print(' ------ ')
    cfg = GPUConfig(N=8, P=312e12, T=20, r=0.4)
    get_report(cfg, name='liuhaotian/llava-v1.5-13b')
    
    print(' ------ ')
    cfg = GPUConfig(N=8, P=78e12, T=10, r=0.4)
    get_report(cfg, name='liuhaotian/llava-v1.5-7b')

    print(' ------ ')
    cfg = LVMConfig(N=4.2e9, D=0.5e12)
    get_report(cfg, name='microsoft/Phi-3.5-vision-instruct')

    print(' ------ ')
    cfg = CNNConfig(S=4.1e9, I=1.28e6)
    get_report(cfg, name='timm/resnet50.a1_in1k')

    print(' ------ ')
    cfg = CNNConfig(S=0.1e9, I=1.28e6)
    get_report(cfg, name='timm/mobilenetv3_small_100.lamb_in1k')

    print(' ------ ')
    cfg = ViTConfig(H=224, W=224, P=16, C=3, d=768, L=12, r=4, I=14e6, E=1, include_cls_head=False, is_clip=False)
    get_report(cfg, name='google/vit-base-patch16-224-in21k')

    print(' ------ ')
    cfg = CNNConfig(S=17.563e9, I=129e6)
    get_report(cfg, name='Salesforce/blip-image-captioning-base')

    print(' ------ ')
    cfg = ViTConfig(H=224, W=224, P=14, C=3, d=1664, L=48, r=5, I=2.32e9, E=1, include_cls_head=False, is_clip=True)
    get_report(cfg, name='laion/CLIP-ViT-bigG-14-laion2B-39B-b160k')

    print(' ------ ')
    cfg = ViTConfig(H=224, W=224, P=14, C=3, d=1280, L=32, r=4, I=2.32e9, E=1, include_cls_head=False, is_clip=True)
    get_report(cfg, name='laion/CLIP-ViT-H-14-laion2B-s32B-b79K')