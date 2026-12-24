"""Extra views of one RGB photo. No metadata is used in feature extraction."""
import io,json,zipfile,sys
from pathlib import Path
import torch,numpy as np
from PIL import Image
from torchvision.transforms import Resize,ToTensor
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent

@torch.inference_mode()
def clip_features(images,model,norm):
    pixels=torch.stack([ToTensor()(Resize((512,512))(im.convert('RGB'))) for im in images]).to(next(model.parameters()).device)
    out=model(pixel_values=norm(pixels),output_hidden_states=True,interpolate_pos_encoding=True)
    feats=[out.pooler_output]
    for j in (6,9,12):
        x=out.hidden_states[j][:,1:]
        feats.extend([x.mean(1),x.std(1),x.topk(16,dim=1).values.mean(1)])
    return torch.stack(feats,1).cpu().numpy()

