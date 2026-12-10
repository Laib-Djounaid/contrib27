"""Analytic MACs for a ViT given the number of tokens entering each block (prior compute counted separately)."""


def vit_macs(tokens_per_block, dim, mlp_ratio=4.0, n_patches=196, patch=16, num_classes=38):
    macs = n_patches * 3 * patch * patch * dim  # patch embedding
    for n in tokens_per_block:
        macs += n * dim * dim * (4 + 2 * mlp_ratio)  # qkv + proj + mlp
        macs += 2 * n * n * dim  # QK^T and AV
    return macs + dim * num_classes


def model_gmacs(model, num_classes):
    v = model.vit
    dim = v.embed_dim
    ratio = v.blocks[0].mlp.fc1.out_features / dim
    return vit_macs(model.tokens_per_block(), dim, ratio, n_patches=v.patch_embed.num_patches,
                    patch=v.patch_embed.patch_size[0], num_classes=num_classes) / 1e9
