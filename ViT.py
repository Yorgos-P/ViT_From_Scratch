import torch.nn as nn
import torch
import timm
import torch
import torchvision.transforms.v2 as v2


class Patchify(nn.Module):
    def __init__(self, img_size, patch_size, embed_dim, bias = True):
        super().__init__()
        self.patch_size = patch_size
        if img_size % patch_size != 0:
            print("Invalid Patch Size")
            return
        self.proj = nn.Conv2d(in_channels = 3, out_channels = embed_dim, kernel_size = patch_size, stride = patch_size, bias = bias)
    def forward(self, image):
        patches = self.proj(image)
        return patches



class LayerNorm(nn.Module):
    def __init__(self, embed_dim, eps = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embed_dim))
        self.bias = nn.Parameter(torch.zeros(embed_dim))
    def forward(self, input):
        mean = input.mean(dim = -1, keepdim = True)
        var = input.var(dim = -1, keepdim = True, unbiased = False)
        input = (input - mean)/((var + self.eps)**(0.5))
        input = self.weight * input + self.bias
        return input

class MHA(nn.Module):
    def __init__(self, embed_dim, heads, drop_rate, qkv_bias = True):
        super().__init__()
        if embed_dim % heads != 0:
            raise ValueError("embed_dim must be divisible by heads")
        self.heads = heads
        self.head_dim = embed_dim//heads
        self.embed_dim = embed_dim
        self.qkv = nn.Linear(embed_dim, 3*embed_dim)
        self.proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.drop = nn.Dropout(p = drop_rate)
    def forward(self, input):
        B, num_tokens, _ = input.shape
        qkv = self.qkv(input)
        qkv = qkv.reshape(B, num_tokens, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_scores = q @ k.transpose(3,2)
        attn_weights = torch.softmax(attn_scores/((k.shape[-1])**0.5), dim = -1)
        attn_weights = self.drop(attn_weights)
        context_vec = attn_weights @ v
        context_vec = context_vec.permute(0, 2, 1, 3).contiguous()
        context_vec = context_vec.contiguous().view(B, num_tokens, self.embed_dim)
        context_vec = self.proj(context_vec)
        return context_vec
    

class MLP(nn.Module):
    def __init__(self, embed_dim, bias = True):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, 4*embed_dim, bias = bias)
        self.fc2 = nn.Linear(4*embed_dim, embed_dim, bias = bias)
        self.gelu = nn.GELU()
    def forward(self, input):
        result = self.fc2(self.gelu(self.fc1(input)))
        return result


cfg = {
    "img_size": 224,
    "patch_size": 16,
    "embed_dim": 384,
    "heads": 6,
    "drop_rate": 0.3,
    "depth": 12,
    "num_classes": 100
}


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn = MHA(embed_dim = cfg["embed_dim"], heads = cfg["heads"], drop_rate = cfg["drop_rate"])
        self.norm1 = LayerNorm(embed_dim = cfg["embed_dim"])
        self.norm2 = LayerNorm(embed_dim = cfg["embed_dim"])
        self.mlp = MLP(embed_dim = cfg["embed_dim"])
    def forward(self, x):
        shortcut = x
        x = self.norm1(x) #Applying it like this automatically activates the forward method?
        x = self.attn(x)
        x = shortcut + x

        shortcut = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = shortcut + x

        return x

class ViT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.patch_embed = Patchify(cfg["img_size"], cfg["patch_size"], cfg["embed_dim"])
        self.blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["depth"])])
        self.head = nn.Linear(cfg["embed_dim"], cfg["num_classes"], bias = True)
        self.pos_embed = nn.Parameter(torch.zeros(1, (cfg["img_size"]//cfg["patch_size"])**2 + 1, cfg["embed_dim"]))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg["embed_dim"]))
        self.norm = nn.LayerNorm(cfg["embed_dim"])
        nn.init.trunc_normal_(self.pos_embed, std = 0.02)
        nn.init.trunc_normal_(self.cls_token, std = 0.02)
    def forward(self, x):
        B, _, _, _ = x.shape
        token_emb = self.patch_embed(x)
        token_emb = token_emb.flatten(2)
        token_emb = token_emb.transpose(2,1)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, token_emb], dim = 1)
        x = x + self.pos_embed
        x = self.blocks(x)
        x = self.norm(x)
        x = self.head(x[:, 0])
        return x

model = ViT(cfg = cfg)

timm_model = timm.create_model("vit_small_patch16_224", pretrained=True)
timm_state = timm_model.state_dict()


timm_state = {
    k: v for k, v in timm_state.items()
    if not k.startswith("head.")
}


missing, unexpected = model.load_state_dict(timm_state, strict=False)
torch.save(model.state_dict(), "vit_pretrained.pth")





""" 
def dump_param_comparison(model1, model2, outfile="param_compare6.txt"):
    sd1 = model1.state_dict()
    sd2 = model2
    keys = sorted(set(sd1).union(sd2))

    header = f"{'param':40s} {'model1 shape':15s} {'model2 shape':15s}\n"
    line = "-" * len(header.rstrip()) + "\n"

    with open(outfile, "w") as fh:
        fh.write(header)
        fh.write(line)
        for k in keys:
            t1, t2 = sd1.get(k), sd2.get(k)
            shape1 = str(tuple(t1.shape)) if t1 is not None else "—"
            shape2 = str(tuple(t2.shape)) if t2 is not None else "—"
            fh.write(f"{k:40s} {shape1:15s} {shape2:15s}\n")

"""






        
        











    











#class Transformer():

#class MHA():

#class LayerNorm():

