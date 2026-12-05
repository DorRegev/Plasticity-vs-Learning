"""CPU test of models_lib on a model split over two *virtual* GPUs (see virtual_devices.py): tiny random Mistral, Llama,
Qwen2 and Gemma-2 models, every placement of lm_head / hidden states that accelerate can produce. Any operation that mixes two
devices raises, as it would on a real machine.   Run:  python test_multidevice.py   (from this folder)"""
import itertools
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "13_automata", "code"))
import automata_lib as al
import models_lib as ml
from virtual_devices import VirtualDevices, place_split, tag_of
from transformers import (MistralConfig, MistralForCausalLM, LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM,
                          Gemma2Config, Gemma2ForCausalLM)


class Tok:
  bos_token_id, eos_token, unk_token_id = 1, None, None


def tiny(family):
  torch.manual_seed(0)
  c = dict(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
           num_key_value_heads=2, max_position_embeddings=512)
  if family == "mistral":
    m = MistralForCausalLM(MistralConfig(**c))
  elif family == "llama":
    m = LlamaForCausalLM(LlamaConfig(**c))
  elif family == "qwen":
    m = Qwen2ForCausalLM(Qwen2Config(**c, use_sliding_window=False))
  else:
    m = Gemma2ForCausalLM(Gemma2Config(**c, head_dim=16, sliding_window=4096, query_pre_attn_scalar=24,
                                       final_logit_softcapping=3.0, attn_logit_softcapping=2.0, attn_implementation="eager"))
  return m.eval()


def check(family, lm_head, move_hidden):
  m = tiny(family)
  with VirtualDevices():
    place_split(m, 2, lm_head_device=lm_head, move_hidden_states=move_hidden)
    arch = ml.Arch(m, Tok())
    ids = torch.randint(5, 300, (1, 40))
    ids[0, 0] = 1
    inp = {"input_ids": ids, "cand_ids": list(range(5, 15)), "target_col": np.random.randint(0, 10, 39)}
    # lens + sanity check against the model's own output, on two devices
    fp = ml.forward_pass(arch, inp, lens=True, chunk=16)
    # attention capture of heads on both devices, verified against the model's own head outputs
    ver = {}
    with torch.no_grad(), ml.capture_attention(m, [(l, h) for l in range(4) for h in range(4)], lambda *a: None, verify=ver):
      m(input_ids=ids, use_cache=False)
    assert max(ver.values()) < 1e-4, ver
    # mean ablation of heads on both devices (head means from a few texts)
    means = ml.head_means(arch, torch.cat([ids, ids]), batch=1)
    fa = ml.forward_pass(arch, inp, lens=False, ablate=[(0, 1), (3, 2)], means=means)
    # reader on both devices (as the notebook's attention reader: heads of layers on different devices)
    got = {}
    ml.forward_pass(arch, inp, lens=False, watch=[(0, 0), (3, 3)], reader=lambda l, h, p: got.__setitem__((l, h), p.cpu()))
    # induction search + OV
    toks = ml.repeated_random_tokens(2, 8, 3, (5, 300), bos_id=1)
    pm = ml.prefix_matching_scores(arch, toks, 9)
    cs = ml.copying_scores(arch, toks, 9, positions_per_seq=5)
    ov = ml.olsson_ov_scores(arch, vocab_chunk=64)
    assert np.isfinite(pm).all() and np.isfinite(cs).all() and np.isfinite(ov).all()
    assert fp["last_layer_max_diff"] < 1e-4 and set(got) == {(0, 0), (3, 3)}
    assert {tag_of(p) for p in m.parameters()} == {"cuda:0", "cuda:1"}


if __name__ == "__main__":
  for family, lm_head, move_hidden in itertools.product(("mistral", "llama", "qwen", "gemma"), ("cuda:0", "cuda:1"), (False, True)):
    check(family, lm_head, move_hidden)
    print(f"ok: {family:8s} lm_head on {lm_head}, hidden states {'moved to cuda:0' if move_hidden else 'left in place'}")
  print("all multi-device checks passed")
