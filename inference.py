import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import DEVICE
from preprocessing import preprocess


def load_model(checkpoint_path, model_class, device=DEVICE):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"]
    clean_state = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model = model_class()
    model.load_state_dict(clean_state, strict=False)
    model.to(device)
    model.eval()
    print("✅ Model loaded")
    return model


def get_embedding(path, model, device=DEVICE):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Image not found: {path}")
    img_flip = np.fliplr(img)
    batch = np.stack([preprocess(img), preprocess(img_flip)])
    batch = torch.tensor(batch).to(device)
    with torch.no_grad():
        emb = model(batch)
        emb = F.normalize(emb)
        emb = emb.mean(dim=0, keepdim=True)
        emb = F.normalize(emb)
    return emb.cpu().numpy()


def extract_embeddings(pairs, model, device=DEVICE):
    embeddings1, embeddings2, labels = [], [], []
    print("\n🔄 Extracting embeddings...")
    for path1, path2, label in tqdm(pairs):
        try:
            embeddings1.append(get_embedding(path1, model, device))
            embeddings2.append(get_embedding(path2, model, device))
            labels.append(label)
        except Exception as e:
            print(f"Skipping pair: {e}")
    return (
        np.vstack(embeddings1),
        np.vstack(embeddings2),
        np.array(labels),
    )
