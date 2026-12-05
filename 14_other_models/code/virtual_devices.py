"""virtual_devices: a CPU-only stand-in for a model that is split over several GPUs (device_map="auto").

Why: cross-device mistakes (a hidden state on cuda:1 multiplied with a weight on cuda:0) only show on a real
multi-GPU machine. This module tags every tensor with a *virtual* device ("cuda:0", "cuda:1", ...), keeps computing on
the CPU, and raises the same kind of error as PyTorch as soon as one operation mixes two virtual devices:
    RuntimeError: Expected all tensors to be on the same device, cuda:1 and cuda:0 (in aten.sub.Tensor)
It also fails where a CUDA tensor would: .numpy() / np.asarray on a tensor that is not on the CPU.

What it models (as accelerate's device_map="auto" does):
  - every parameter / buffer of a module lives on the module's device;
  - before a module runs, its tensor inputs (also inside tuples and keyword arguments) are moved to its device;
  - outputs stay where they were computed, except that (optionally) the final outputs of the whole model are moved to
    the device of the input ids (accelerate's io_same_device).

What it does not model: memory, speed, real CUDA kernels. Use as
    with VirtualDevices():
        place(model, {...})      # or place_split(model, n_devices=2)
        ... run any code ...
"""
import weakref
from contextlib import contextmanager

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

_TAGS = {}      # id(tensor) -> (weakref, device string)
_ENABLED = [False]
_INDEX_OPS = ("aten::index.Tensor", "aten::index_put", "aten::index_put_", "aten::_index_put_impl_", "aten::index.Tensor_out")


def _vname(device):
  """'cuda:1' for a virtual device spec (str / torch.device / int), None for 'cpu' or no device."""
  if device is None:
    return None
  if isinstance(device, int):
    return f"cuda:{device}"
  d = torch.device(device) if isinstance(device, str) else device
  if d.type == "cpu":
    return None
  return f"cuda:{d.index or 0}"


def tag_of(t):
  rec = _TAGS.get(id(t))
  if rec is not None and rec[0]() is t:
    return rec[1]
  return None


def set_tag(t, name):
  if name is None:
    _TAGS.pop(id(t), None)
    return t
  key = id(t)
  _TAGS[key] = (weakref.ref(t, lambda _r, k=key: _TAGS.pop(k, None) if _TAGS.get(k, (None,))[0] is _r else None), name)
  return t


def _flatten(x):
  if isinstance(x, torch.Tensor):
    yield x
  elif isinstance(x, (list, tuple)):
    for y in x:
      yield from _flatten(y)
  elif isinstance(x, dict):
    for y in x.values():
      yield from _flatten(y)


def _map_tensors(x, fn):
  if isinstance(x, torch.Tensor):
    return fn(x)
  if isinstance(x, tuple) and hasattr(x, "_fields"):
    return type(x)(*[_map_tensors(y, fn) for y in x])
  if isinstance(x, (list, tuple)):
    return type(x)(_map_tensors(y, fn) for y in x)
  if isinstance(x, dict):
    return {k: _map_tensors(v, fn) for k, v in x.items()}
  return x


class _Dispatch(TorchDispatchMode):
  """Checks that the (non-scalar) tensors of every op share a virtual device, and tags the outputs."""

  def __torch_dispatch__(self, func, types, args=(), kwargs=None):
    kwargs = kwargs or {}
    skip = set()
    if str(func.overloadpacket) in ("aten.index", "aten.index_put", "aten.index_put_", "aten._index_put_impl_"):
      for idx in args[1] if isinstance(args[1], (list, tuple)) else []:   # CPU index tensors are fine for CUDA tensors
        if isinstance(idx, torch.Tensor) and tag_of(idx) is None:
          skip.add(id(idx))
    seen = {}
    for t in _flatten((args, kwargs)):
      if id(t) in skip or t.dim() == 0:
        continue
      seen.setdefault(tag_of(t), func)
    if len(seen) > 1:
      names = sorted(str(k or "cpu") for k in seen)
      raise RuntimeError(f"Expected all tensors to be on the same device, but got {' and '.join(names)} (in {func})")
    out = func(*args, **kwargs)
    dev = next((k for k in seen if k is not None), None)
    if dev is None:                       # only scalars / cpu tensors: a 0-dim CUDA tensor keeps its device
      dev = next((tag_of(t) for t in _flatten((args, kwargs)) if tag_of(t)), None)
    if dev is not None:
      _map_tensors(out, lambda t: set_tag(t, dev) if tag_of(t) is None else t)
    return out


class _Function(TorchFunctionMode):
  """Makes .device, .to(), .cuda(), .cpu(), device= arguments and .numpy() behave as if the tensors were on GPUs."""

  def __torch_function__(self, func, types, args=(), kwargs=None):
    kwargs = dict(kwargs or {})
    name = getattr(func, "__name__", "")
    owner = getattr(func, "__self__", None)
    if name == "__get__" and owner is torch.Tensor.device:
      return torch.device(tag_of(args[0]) or "cpu")
    if name == "__get__" and owner is torch.Tensor.is_cuda:
      return tag_of(args[0]) is not None
    qual = getattr(func, "__qualname__", "").replace("TensorBase.", "Tensor.")
    if name in ("numpy", "__array__", "tolist") and qual.startswith("Tensor.") and tag_of(args[0]) is not None:
      raise TypeError(f"can't convert {tag_of(args[0])} device type tensor to numpy. Use Tensor.cpu() to copy the tensor "
                      "to host memory first.")
    if qual in ("Tensor.to", "Tensor.cuda", "Tensor.cpu", "Tensor.type"):
      return self._move(func, args, kwargs)
    # factory functions with a device argument (torch.tensor, arange, zeros, as_tensor, full, ...)
    dev_kw = kwargs.get("device")
    if dev_kw is not None:
      v = _vname(dev_kw)
      kwargs["device"] = "cpu"
      out = func(*args, **kwargs)
      if isinstance(out, torch.Tensor):
        set_tag(out, v)
      return out
    return func(*args, **kwargs)

  def _move(self, func, args, kwargs):
    t = args[0]
    target, rest = "keep", []
    qn = getattr(func, "__qualname__", "").replace("TensorBase.", "Tensor.")
    if qn == "Tensor.cpu":
      target = None
    elif qn == "Tensor.cuda":
      dev = args[1] if len(args) > 1 and not isinstance(args[1], bool) else kwargs.pop("device", None)
      target = _vname(dev if dev is not None else 0)
      args = (t,)
    elif qn == "Tensor.to":
      new = []
      for a in args[1:]:
        if isinstance(a, torch.Tensor):
          target = tag_of(a)
          new.append(a)
        elif isinstance(a, (str, torch.device)) and not (isinstance(a, str) and a in ("float", "half")):
          target = _vname(a)
          new.append("cpu")
        else:
          new.append(a)
      if kwargs.get("device") is not None:
        target = _vname(kwargs["device"])
        kwargs["device"] = "cpu"
      args = (t, *new)
    if target == "keep":
      return func(*args, **kwargs)
    out = func(*args, **kwargs)
    if out is t and tag_of(t) != target:
      out = out.clone()
    return set_tag(out, target)


@contextmanager
def VirtualDevices():
  """Activate the simulation for the code inside the with-block."""
  _ENABLED[0] = True
  try:
    with _Function(), _Dispatch():
      yield
  finally:
    _ENABLED[0] = False
    _TAGS.clear()


def move_to(x, device):
  """Recursively move the tensors in x to a virtual device (like accelerate's send_to_device)."""
  return _map_tensors(x, lambda t: t if tag_of(t) == device else t.to(device))


def place(model, plan, outputs_to_input_device=True, move_hidden_states=False):
  """plan: {module path: 'cuda:N'} for submodules, e.g. {'model.embed_tokens': 'cuda:0', 'model.layers.0': 'cuda:0', ...,
  'model.norm': 'cuda:1', 'lm_head': 'cuda:1'}. Tags the parameters and buffers of each and registers accelerate-like
  hooks: tensor inputs are moved to the module's device before it runs. Unlisted submodules (inside a listed one) follow
  their parent; the rotary embedding must be listed.
  outputs_to_input_device: the model's final outputs (logits ...) are moved to the device of the input ids, as accelerate
  does for the top-level module.  move_hidden_states: also the hidden_states tuple (False = they stay where computed)."""
  modules = dict(model.named_modules())
  for path, dev in plan.items():
    mod = modules[path]
    for p in list(mod.parameters()) + list(mod.buffers()):
      set_tag(p, dev)
    mod.register_forward_pre_hook(lambda m, a, kw, dev=dev: (move_to(a, dev), move_to(kw, dev)), with_kwargs=True)
  if outputs_to_input_device:
    def top_hook(m, a, kw, out):
      ids = kw.get("input_ids", a[0] if a else None)
      dev = tag_of(ids) or "cuda:0"
      for key in list(out.keys()):
        if key == "hidden_states" and not move_hidden_states:
          continue
        out[key] = move_to(out[key], dev)
      return out
    model.register_forward_hook(top_hook, with_kwargs=True)
  return model


def place_split(model, n_devices=2, lm_head_device=None, **kw):
  """Embedding + rotary on cuda:0, the decoder layers split into n_devices contiguous blocks, the final norm on the last
  device, lm_head on lm_head_device (default: the last device)."""
  layers = model.model.layers
  n = len(layers)
  plan = {"model.embed_tokens": "cuda:0", "model.rotary_emb": "cuda:0"}
  for i in range(n):
    plan[f"model.layers.{i}"] = f"cuda:{min(n_devices - 1, i * n_devices // n)}"
  last = f"cuda:{n_devices - 1}"
  plan["model.norm"] = last
  plan["lm_head"] = lm_head_device or last
  if model.lm_head.weight is model.model.embed_tokens.weight:   # tied weights (Gemma) live on one device
    plan["lm_head"] = plan["model.embed_tokens"]
  return place(model, plan, **kw)
