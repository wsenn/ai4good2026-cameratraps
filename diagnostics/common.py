import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from iwildcam.data import IMAGENET_MEAN, IMG_ROOT, build_transform, image_dir_for
from iwildcam.models import build_model


def detected(frames):
    index = pd.read_csv(IMG_ROOT / "crops_s448" / "index.csv")
    index = index[(index.conf >= 0.6) & index.image_id.isin(frames.image_id)]
    if index.empty:
        raise ValueError("No frames match the crop index")
    boxes = index.groupby("image_id")[["x", "y", "w", "h"]].apply(lambda d: d.to_numpy().tolist())
    return frames.join(boxes.rename("boxes"), on="image_id", how="inner").reset_index(drop=True)


def baseline(checkpoint, n_classes, split, seed):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state.get("config", {})
    if config.get("split", split) != split or config.get("seed", seed) != seed:
        raise ValueError(f"Expected {split} seed {seed} in {checkpoint}")
    model = build_model("resnet18", n_classes, pretrained=False)
    model.load_state_dict(state["model"])
    return model.eval()


class Photos(Dataset):
    def __init__(self, rows, variant):
        self.rows = rows[["file_name", "boxes", "y"]].to_dict("records")
        self.variant = variant
        self.transform = build_transform(224)
        self.fill = tuple(round(v * 255) for v in IMAGENET_MEAN)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image = Image.open(image_dir_for(224) / row["file_name"]).convert("RGB")
        if self.variant != "full":
            width, height = image.size
            rects = [
                (round(x * width), round(y * height), round((x + w) * width), round((y + h) * height))
                for x, y, w, h in row["boxes"]
            ]
            if self.variant == "background":
                draw = ImageDraw.Draw(image)
                for rect in rects:
                    draw.rectangle(rect, fill=self.fill)
            elif self.variant == "animal":
                out = Image.new("RGB", image.size, self.fill)
                for rect in rects:
                    out.paste(image.crop(rect), rect[:2])
                image = out
        return self.transform(image), row["y"], i
