# Training backbones

| `--backbone` | `--size` | Initialization weights |
|---|---|---|
| `dinov3` | B, L | Local DINOv3 ViT-B/16 or ViT-L/16 weights under `--weights-root` |
| `sak` | B, L | SAK student weights `LB_s1.pth` or `LL_s1.pth` under `--weights-root`, plus the original teachers |
| `radio` | B, L | `radio_v2.5-b` or `radio_v2.5-l` via the bundled RADIO hub loader |
| `vggt` | L | `facebook/VGGT-1B` with the ViT-L adapter |
| `da3` | L | `depth-anything/DA3METRIC-LARGE` |

For SAK, RADIO, VGGT or DA3, install `requirements-backbones.txt` in the training environment. The NYU recipes use 448×576 inputs for DINOv3. Select the dedicated 448×560 recipes for VGGT and DA3. The supplied recipes default to two views per example. [Recipes and weights](README.md#recipes-and-weights)

## Pretrained weight revisions

| Hugging Face model | Weight revision |
|---|---|
| [timm/samvit_large_patch16.sa1b](https://huggingface.co/timm/samvit_large_patch16.sa1b/tree/db002ae3b755fc2fd28a9bdd13379c3c9101ab67) | `db002ae3b755` |
| [timm/vit_large_patch14_dinov2.lvd142m](https://huggingface.co/timm/vit_large_patch14_dinov2.lvd142m/tree/4741e1cafbf45415e77074bb0cb42dba76c8684a) | `4741e1cafbf4` |
| [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9) | `860abec7937d` |
| [depth-anything/DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE/tree/4010e39f3634a45bc60553321fb49fb760bd594e) | `4010e39f3634` |
| [timm/vit_large_patch14_clip_336.laion2b_ft_in12k_in1k](https://huggingface.co/timm/vit_large_patch14_clip_336.laion2b_ft_in12k_in1k/tree/f0e21dfae3cc387c67d0a1cc359230434ac79f13) | `f0e21dfae3cc` |
