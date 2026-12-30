from pathlib import Path
import torch

def load_visual_model(model_dir, device):
    from lingbot_vision import load_pretrained_backbone
    folder=Path(model_dir).resolve()
    if not (folder/'model.pt').is_file():
        raise FileNotFoundError(f'Expected local checkpoint {folder / "model.pt"}. Run get_weights.py first.')
    dtype=torch.bfloat16 if device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float32
    model,dim=load_pretrained_backbone(repo_id_or_path=str(folder),variant='small',device=str(device),dtype=dtype,local_files_only=True)
    if dim!=384 or model.patch_size!=16:
        raise ValueError(f'Expected LingBot-Vision Small (384, patch 16), got {dim}, {model.patch_size}')
    return model.eval(),dtype

@torch.no_grad()
def pooled_features(model,x,device,dtype):
    from lingbot_vision import extract_patch_tokens
    tokens,grid=extract_patch_tokens(model,x,str(device),dtype)
    if tokens.ndim!=3 or tokens.shape[1]!=grid[0]*grid[1] or tokens.shape[2]!=384:
        raise RuntimeError(f'Unexpected patch token shape: {tokens.shape}, grid={grid}')
    tokens=tokens.float()
    # Pool normalized patch tokens: mean for global information, max for salient local features.
    f=torch.cat([tokens.mean(1),tokens.amax(1)],dim=1)
    if not torch.isfinite(f).all():raise RuntimeError('Non-finite backbone features')
    return f.cpu()

