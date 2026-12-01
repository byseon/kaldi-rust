"""Select a compute device for the affine products in chain TDNN training."""
from dataclasses import dataclass
import sys


def add_device_arguments(parser):
    parser.add_argument("--use-gpu", choices=("no", "optional", "yes", "wait"),
                        help="default is CPU; optional allows CPU if the selected GPU is unavailable")
    parser.add_argument("--gpu-backend", choices=("wgpu", "torch"),
                        help="require this GPU backend unless --use-gpu=optional (GPU default: wgpu)")
    parser.add_argument("--torch-device", choices=("cuda", "mps"),
                        help="select the PyTorch device (PyTorch default: CUDA if available, then MPS)")


@dataclass(frozen=True)
class DeviceRequest:
    mode: str
    backend: str
    torch_device: str | None


def device_request(parser, args, *, stacked=False):
    if args.use_gpu == "wait":
        parser.error("--use-gpu=wait is unsupported; use yes to require a GPU or optional to allow CPU")
    if args.use_gpu == "no" and (args.gpu_backend or args.torch_device):
        parser.error("--use-gpu=no conflicts with --gpu-backend and --torch-device")
    if args.torch_device and args.gpu_backend == "wgpu":
        parser.error("--torch-device requires the torch backend")
    mode = args.use_gpu or ("yes" if args.gpu_backend or args.torch_device else "no")
    if stacked and mode == "yes":
        parser.error("the stacked-network trainer is CPU-only")
    backend = args.gpu_backend or ("torch" if args.torch_device else "wgpu")
    return DeviceRequest(mode, backend, args.torch_device)


def _torch_matmul(torch, np, device):
    def operand(data, rows, cols, transpose):
        # The native interface supplies little-endian column-major f32 matrices.
        # Make a writable, native-endian copy before sharing it with Torch.
        host = np.frombuffer(data, dtype="<f4").astype(np.float32).reshape(cols, rows)
        matrix = torch.from_numpy(host).to(device)
        return matrix if transpose else matrix.T

    def multiply(a, a_rows, a_cols, transpose_a, b, b_rows, b_cols, transpose_b):
        left = operand(a, a_rows, a_cols, transpose_a)
        right = operand(b, b_rows, b_cols, transpose_b)
        result = (left @ right).cpu().numpy()
        return result.astype("<f4", copy=False).tobytes(order="F")

    return multiply


class _DeviceUnavailable(RuntimeError):
    pass


def _configure_torch(net, requested):
    try:
        import numpy as np
        import torch
    except ModuleNotFoundError as exc:
        if exc.name not in ("torch", "numpy"):
            raise
        raise _DeviceUnavailable(f"missing {exc.name}; install kaldi-rust[torch]") from exc

    if requested in (None, "cuda") and torch.cuda.is_available():
        index = torch.cuda.current_device()
        device = f"cuda:{index}"
        label = f"{device} ({torch.cuda.get_device_name(index)})"
    elif requested in (None, "mps") and torch.backends.mps.is_available():
        device = "mps"
        get_name = getattr(torch.backends.mps, "get_name", None)
        label = f"mps ({get_name()})" if get_name is not None else device
    else:
        raise _DeviceUnavailable(f"PyTorch has no available {requested or 'CUDA or MPS'} device")
    net._use_torch(_torch_matmul(torch, np, device))
    return label


def configure_device(net, request, *, stacked=False):
    """Return report fields and record the actual device on stderr."""
    backend, device = "Rust CPU", "cpu"
    if request is not None and request.mode != "no":
        try:
            if stacked:
                raise _DeviceUnavailable("the stacked-network trainer is CPU-only")
            if request.backend == "wgpu":
                try:
                    device = net._use_wgpu()
                except LookupError as exc:
                    raise _DeviceUnavailable(str(exc)) from exc
                backend = "Rust wgpu"
            else:
                device = _configure_torch(net, request.torch_device)
                backend = "PyTorch"
        except _DeviceUnavailable as exc:
            if request.mode != "optional":
                raise
            print(f"{request.backend} unavailable: {exc}. Falling back to CPU.", file=sys.stderr)
    if backend == "Rust CPU" and not stacked:
        net._use_cpu()
    print(f"Training device: {backend} ({device})", file=sys.stderr)
    return {"backend": f"{backend} LF-MMI TDNN", "device": device}
