import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .experiment import save_result

WEIGHTS_URL = "https://pytorch.s3.us-east-1.amazonaws.com/models/resnet18-f37072fd.pth"
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
IMAGE_URL = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"
IMAGE_SHA256 = "f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_asset(path: Path, url: str, expected_sha256: str) -> Path:
    if path.exists() and digest(path) == expected_sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        download = Path(temporary.name)
    try:
        with urlopen(url, timeout=60) as response, download.open("wb") as target:
            shutil.copyfileobj(response, target)
        if digest(download) != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for downloaded asset {path.name}")
        download.replace(path)
    finally:
        download.unlink(missing_ok=True)
    return path


def capture_logits(output: Path, cache: Path, image: Path | None) -> list[int]:
    try:
        import torch
        import torchvision
        from torchvision.io import ImageReadMode, decode_image
        from torchvision.models import ResNet18_Weights, resnet18
    except ModuleNotFoundError as error:
        raise RuntimeError("ResNet-18 requires `uv run --extra cuda --extra model kernalagent ...`.") from error

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for the model workload")
    weights_path = fetch_asset(cache / "resnet18-f37072fd.pth", WEIGHTS_URL, WEIGHTS_SHA256)
    image_source = "user-supplied image"
    if image is None:
        image = fetch_asset(cache / "dog.jpg", IMAGE_URL, IMAGE_SHA256)
        image_source = IMAGE_URL
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model = model.eval().cuda()
    batch = weights.transforms()(decode_image(str(image), mode=ImageReadMode.RGB)).unsqueeze(0).cuda()
    with torch.inference_mode():
        logits = model(batch).cpu()

    shape = list(logits.shape)
    save_result(output, {
        "shape": shape,
        "values": logits.flatten().tolist(),
        "workload": {
            "model": "TorchVision ResNet-18 IMAGENET1K_V1",
            "model_device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "weights_source": WEIGHTS_URL,
            "weights_sha256": WEIGHTS_SHA256,
            "image": image.name,
            "image_source": image_source,
            "image_sha256": digest(image),
            "model_input_shape": list(batch.shape),
            "model_output_shape": shape,
            "top1": weights.meta["categories"][logits.argmax().item()],
        },
    })
    return shape
