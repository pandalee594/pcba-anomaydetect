import os
from pathlib import Path

import cv2
import torch
import torchvision.models as models
# import clip
from PIL import Image
from torchvision import transforms
from sklearn.decomposition import PCA
import numpy as np


# Base Wrapper Class
class VisionTransformerWrapper:
    def __init__(self, model_name, device, smaller_edge_size=224, half_precision=False):
        self.device = device
        self.smaller_edge_size = smaller_edge_size
        self.half_precision = half_precision
        self.model_name = model_name
        self.model = self.load_model()

    def load_model(self):
        raise NotImplementedError("This method should be overridden in a subclass")
    
    def extract_features(self, img_tensor):
        raise NotImplementedError("This method should be overridden in a subclass")


# ViT-B/16 Wrapper
class ViTWrapper(VisionTransformerWrapper):
    def load_model(self):
        if self.model_name == "vit_b_16":
            model = models.vit_b_16(weights = models.ViT_B_16_Weights.DEFAULT)
            self.transform = models.ViT_B_16_Weights.DEFAULT.transforms()
            self.grid_size = (14,14)
        elif self.model_name == "vit_b_32":
            model = models.vit_b_32(weights = models.ViT_B_32_Weights.DEFAULT)
            self.transform = models.ViT_B_32_Weights.DEFAULT.transforms()
            self.grid_size = (7,7)
        elif self.model_name == "vit_l_16":
            model = models.vit_l_16(weights = models.ViT_L_16_Weights.DEFAULT)
            self.transform = models.ViT_L_16_Weights.DEFAULT.transforms()
            self.grid_size = (14,14)
        elif self.model_name == "vit_l_32":
            model = models.vit_l_32(weights = models.ViT_L_32_Weights.DEFAULT)
            self.transform = models.ViT_L_32_Weights.DEFAULT.transforms()
            self.grid_size = (7,7)
        else:
            raise ValueError(f"Unknown ViT model name: {self.model_name}")
        
        model.eval()
        # print(self.transform)

        return model.to(self.device)
    
    def prepare_image(self, img):
        if isinstance(img, str):
            img = Image.open(img).convert("RGB")
        elif isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        img_tensor = self.transform(img).unsqueeze(0)
        return img_tensor, self.grid_size

    def extract_features(self, img_tensor):
        with torch.no_grad():
            img_tensor = img_tensor.to(self.device)
            patches = self.model._process_input(img_tensor)
            class_token = self.model.class_token.expand(patches.size(0), -1, -1)
            patches = torch.cat((class_token, patches), dim=1)
            patch_features = self.model.encoder(patches)
            return patch_features[:, 1:, :].squeeze().cpu().numpy()  # Exclude the class token

    def get_embedding_visualization(self, tokens, grid_size = (14,14), resized_mask=None, normalize=True):
        pca = PCA(n_components=3, svd_solver='randomized')
        if resized_mask is not None:
            tokens = tokens[resized_mask]
        reduced_tokens = pca.fit_transform(tokens.astype(np.float32))
        if resized_mask is not None:
            tmp_tokens = np.zeros((*resized_mask.shape, 3), dtype=reduced_tokens.dtype)
            tmp_tokens[resized_mask] = reduced_tokens
            reduced_tokens = tmp_tokens
        reduced_tokens = reduced_tokens.reshape((*self.grid_size, -1))
        if normalize:
            normalized_tokens = (reduced_tokens-np.min(reduced_tokens))/(np.max(reduced_tokens)-np.min(reduced_tokens))
            return normalized_tokens
        else:
            return reduced_tokens

    def compute_background_mask(self, img_features, grid_size, threshold = 10, masking_type = False):
        # No masking for ViT supported at the moment... (Only DINOv2)
        return np.ones(img_features.shape[0], dtype=bool)
    

# DINOv2 Wrapper
class DINOv2Wrapper(VisionTransformerWrapper):
    def load_model(self):
        model = torch.hub.load('facebookresearch/dinov2', self.model_name)
        model.eval()

        # print(f"Loaded model: {self.model_name}")
        # print("Resizing images to", self.smaller_edge_size)

        # Set transform for DINOv2
        self.transform = transforms.Compose([
            transforms.Resize(size=self.smaller_edge_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), # imagenet defaults
            ])
        
        return model.to(self.device)
    
    def prepare_image(self, img):
        if isinstance(img, str):
            img = Image.open(img).convert("RGB")
        elif isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        image_tensor = self.transform(img)
        # Crop image to dimensions that are a multiple of the patch size
        height, width = image_tensor.shape[1:] # C x H x W
        cropped_width, cropped_height = width - width % self.model.patch_size, height - height % self.model.patch_size
        image_tensor = image_tensor[:, :cropped_height, :cropped_width]

        grid_size = (cropped_height // self.model.patch_size, cropped_width // self.model.patch_size)
        return image_tensor, grid_size
    

    def extract_features(self, image_tensor):
        with torch.inference_mode():
            if self.half_precision:
                image_batch = image_tensor.unsqueeze(0).half().to(self.device)
            else:
                image_batch = image_tensor.unsqueeze(0).to(self.device)

            tokens = self.model.get_intermediate_layers(image_batch)[0].squeeze()
        return tokens.cpu().numpy()


    def get_embedding_visualization(self, tokens, grid_size, resized_mask=None, normalize=True):
        pca = PCA(n_components=3, svd_solver='randomized')
        if resized_mask is not None:
            tokens = tokens[resized_mask]
        reduced_tokens = pca.fit_transform(tokens.astype(np.float32))
        if resized_mask is not None:
            tmp_tokens = np.zeros((*resized_mask.shape, 3), dtype=reduced_tokens.dtype)
            tmp_tokens[resized_mask] = reduced_tokens
            reduced_tokens = tmp_tokens
        reduced_tokens = reduced_tokens.reshape((*grid_size, -1))
        if normalize:
            normalized_tokens = (reduced_tokens-np.min(reduced_tokens))/(np.max(reduced_tokens)-np.min(reduced_tokens))
            return normalized_tokens
        else:
            return reduced_tokens


    def compute_background_mask_from_image(self, image, threshold = 10, masking_type = None):
        image_tensor, grid_size = self.prepare_image(image)
        tokens = self.extract_features(image_tensor)
        return self.compute_background_mask(tokens, grid_size, threshold, masking_type)


    def compute_background_mask(self, img_features, grid_size, threshold = 10, masking_type = False, kernel_size = 3, border = 0.2):
        # Kernel size for morphological operations should be odd
        pca = PCA(n_components=1, svd_solver='randomized')
        first_pc = pca.fit_transform(img_features.astype(np.float32))
        if masking_type == True:
            mask = first_pc > threshold
            # test whether the center crop of the images is kept (adaptive masking), adapt if your objects of interest are not centered!
            m = mask.reshape(grid_size)[int(grid_size[0] * border):int(grid_size[0] * (1-border)), int(grid_size[1] * border):int(grid_size[1] * (1-border))]
            if m.sum() <=  m.size * 0.35:
                mask = - first_pc > threshold
            # postprocess mask, fill small holes in the mask, enlarge slightly
            mask = cv2.dilate(mask.astype(np.uint8), np.ones((kernel_size, kernel_size), np.uint8)).astype(bool)
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8)).astype(bool)
        elif masking_type == False:
            mask = np.ones_like(first_pc, dtype=bool)
        return mask.squeeze()


DINOV3_MODEL_IDS = {
    "dinov3-vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3-vits16plus": "facebook/dinov3-vits16plus-pretrain-lvd1689m",
    "dinov3-vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dinov3-vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
}

DINOV3_HUB_FACTORIES = {
    "dinov3-vits16": "dinov3_vits16",
    "dinov3-vits16plus": "dinov3_vits16plus",
    "dinov3-vitb16": "dinov3_vitb16",
    "dinov3-vitl16": "dinov3_vitl16",
}

DINOV3_DEFAULT_WEIGHT_FILES = {
    "dinov3-vits16": "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "dinov3-vits16plus": "dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
    "dinov3-vitb16": "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "dinov3-vitl16": "dinov3_vitl16_pretrain_lvd1689m-a955f4ea.pth",
}

DINOV3_LOCAL = Path(__file__).resolve().parents[1] / "dinov3"
DINOV3_WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"
# Project-root folder where user drops Meta-approved .pth files
PROJECT_DINOV3_WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "dinov3_weight"


def resolve_dinov3_model_id(model_name: str) -> str:
    if model_name in DINOV3_MODEL_IDS:
        return DINOV3_MODEL_IDS[model_name]
    if model_name.startswith("facebook/dinov3"):
        return model_name
    raise ValueError(
        f"Unknown DINOv3 model name: {model_name}. "
        f"Use one of {list(DINOV3_MODEL_IDS)} or a HuggingFace model id."
    )


def resolve_dinov3_hub_name(model_name: str) -> str:
    if model_name in DINOV3_HUB_FACTORIES:
        return DINOV3_HUB_FACTORIES[model_name]
    raise ValueError(
        f"Unknown DINOv3 model name: {model_name}. "
        f"Use one of {list(DINOV3_HUB_FACTORIES)}."
    )


def resolve_dinov3_weights(model_name: str, weights: str | None = None) -> str | None:
    """Resolve local weights path; returns None if not found."""
    if weights:
        path = Path(weights).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"DINOv3 weights not found: {path}")
        return str(path.resolve())

    env_weights = os.environ.get("DINOV3_WEIGHTS")
    if env_weights:
        path = Path(env_weights).expanduser()
        if path.is_file():
            return str(path.resolve())

    default_name = DINOV3_DEFAULT_WEIGHT_FILES.get(model_name)
    if default_name:
        for candidate in (
            PROJECT_DINOV3_WEIGHTS_DIR / default_name,
            DINOV3_WEIGHTS_DIR / default_name,
            DINOV3_LOCAL / default_name,
        ):
            if candidate.is_file():
                return str(candidate.resolve())
    return None


# DINOv3 Wrapper (Meta local repo + optional local weights)
class DINOv3Wrapper(VisionTransformerWrapper):
    def __init__(
        self,
        model_name,
        device,
        smaller_edge_size=224,
        half_precision=False,
        weights: str | None = None,
    ):
        self.weights_path = weights
        super().__init__(model_name, device, smaller_edge_size, half_precision)

    def load_model(self):
        import sys

        if not DINOV3_LOCAL.is_dir():
            raise FileNotFoundError(
                f"DINOv3 repo not found at {DINOV3_LOCAL}. "
                "Clone https://github.com/facebookresearch/dinov3 there."
            )

        dinov3_root = str(DINOV3_LOCAL)
        if dinov3_root not in sys.path:
            sys.path.insert(0, dinov3_root)

        from dinov3.hub.backbones import (
            dinov3_vitb16,
            dinov3_vitl16,
            dinov3_vits16,
            dinov3_vits16plus,
        )

        factories = {
            "dinov3_vits16": dinov3_vits16,
            "dinov3_vits16plus": dinov3_vits16plus,
            "dinov3_vitb16": dinov3_vitb16,
            "dinov3_vitl16": dinov3_vitl16,
        }
        hub_name = resolve_dinov3_hub_name(self.model_name)
        factory = factories[hub_name]
        self.hub_name = hub_name

        weights_path = resolve_dinov3_weights(self.model_name, self.weights_path)
        if weights_path:
            print(f"Loading DINOv3 weights from: {weights_path}")
            model = factory(pretrained=True, weights=weights_path)
            self.weights_source = weights_path
        else:
            print(
                "No local DINOv3 weights found; trying Meta CDN download. "
                "If this fails, download weights after Meta approval and pass "
                f"--weights or place under {DINOV3_WEIGHTS_DIR}/"
            )
            try:
                model = factory(pretrained=True)
                self.weights_source = "meta_cdn"
            except Exception as exc:
                default_name = DINOV3_DEFAULT_WEIGHT_FILES.get(self.model_name, "<model>.pth")
                raise RuntimeError(
                    "Failed to load DINOv3 weights. Meta/HuggingFace weights require "
                    "registration before download.\n"
                    "1) Request access: https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/\n"
                    f"2) Save the .pth under {PROJECT_DINOV3_WEIGHTS_DIR}/ "
                    f"or {DINOV3_WEIGHTS_DIR}/ as {default_name}\n"
                    "   or run with --weights /path/to/weights.pth\n"
                    f"Original error: {exc}"
                ) from exc

        model.eval()
        self.patch_size = model.patch_size
        self.hf_model_id = resolve_dinov3_model_id(self.model_name)

        self.transform = transforms.Compose([
            transforms.Resize(
                size=self.smaller_edge_size,
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ])

        print(f"Loaded DINOv3 ({hub_name}) from local repo: {DINOV3_LOCAL}")
        return model.to(self.device)

    def prepare_image(self, img):
        if isinstance(img, str):
            img = Image.open(img).convert("RGB")
        elif isinstance(img, np.ndarray):
            img = Image.fromarray(img)

        image_tensor = self.transform(img)
        height, width = image_tensor.shape[1:]
        cropped_width = width - width % self.patch_size
        cropped_height = height - height % self.patch_size
        image_tensor = image_tensor[:, :cropped_height, :cropped_width]

        grid_size = (cropped_height // self.patch_size, cropped_width // self.patch_size)
        return image_tensor, grid_size

    def extract_features(self, image_tensor, n_last_layers: int | None = None):
        """Patch tokens from the last ``n_last_layers`` blocks.

        ``n_last_layers=1`` (default): top block only — original behavior.
        ``n_last_layers>1``: L2-normalize each block then concat channels
        (e.g. 4 ≈ mid-high + top fusion; set back to 1 to roll back).
        """
        n = int(n_last_layers if n_last_layers is not None else getattr(self, "n_last_layers", 1))
        n = max(1, n)
        with torch.inference_mode():
            if self.half_precision:
                image_batch = image_tensor.unsqueeze(0).half().to(self.device)
            else:
                image_batch = image_tensor.unsqueeze(0).to(self.device)

            layer_tokens = self.model.get_intermediate_layers(image_batch, n=n)
            if n == 1:
                return layer_tokens[0].squeeze(0).float().cpu().numpy()

            parts = []
            for tok in layer_tokens:
                x = tok.squeeze(0).float()
                x = x / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-8)
                parts.append(x)
            return torch.cat(parts, dim=-1).cpu().numpy()

    def get_embedding_visualization(self, tokens, grid_size, resized_mask=None, normalize=True):
        pca = PCA(n_components=3, svd_solver="randomized")
        if resized_mask is not None:
            tokens = tokens[resized_mask]
        reduced_tokens = pca.fit_transform(tokens.astype(np.float32))
        if resized_mask is not None:
            tmp_tokens = np.zeros((*resized_mask.shape, 3), dtype=reduced_tokens.dtype)
            tmp_tokens[resized_mask] = reduced_tokens
            reduced_tokens = tmp_tokens
        reduced_tokens = reduced_tokens.reshape((*grid_size, -1))
        if normalize:
            normalized_tokens = (reduced_tokens - np.min(reduced_tokens)) / (
                np.max(reduced_tokens) - np.min(reduced_tokens)
            )
            return normalized_tokens
        return reduced_tokens

    def compute_background_mask(self, img_features, grid_size, threshold=10, masking_type=False):
        return np.ones(img_features.shape[0], dtype=bool)


def get_model(
    model_name,
    device,
    smaller_edge_size=448,
    weights: str | None = None,
    n_last_layers: int = 1,
):
    print(f"Loading model: {model_name}")
    print(f"Device: {device}")
    print(f"Smaller edge size: {smaller_edge_size}")

    if model_name.startswith("vit"):
        wrapper = ViTWrapper(model_name, device, smaller_edge_size)
    elif model_name.startswith("dinov2"):
        wrapper = DINOv2Wrapper(model_name, device, smaller_edge_size)
    elif model_name.startswith("dinov3") or model_name.startswith("facebook/dinov3"):
        short_name = model_name
        if model_name.startswith("facebook/dinov3"):
            for alias, hf_id in DINOV3_MODEL_IDS.items():
                if hf_id == model_name:
                    short_name = alias
                    break
        wrapper = DINOv3Wrapper(short_name, device, smaller_edge_size, weights=weights)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    wrapper.n_last_layers = max(1, int(n_last_layers))
    if wrapper.n_last_layers > 1:
        print(f"Feature layers: last {wrapper.n_last_layers} blocks (concat)")
    return wrapper
