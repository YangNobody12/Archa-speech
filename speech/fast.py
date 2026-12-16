"""Faster speaking: Qwen2's one-token step with a preallocated cache, replayed as a CUDA graph.

About 3-4x faster than calling the Hugging Face model token by token. Use it like the model it wraps:

    model.qwen = Graph(model.qwen)        # bfloat16 Qwen2Model, batch of one

speak() then works unchanged. The step is recorded once per cache size the text needs.
"""
from types import SimpleNamespace

import torch
import torch.nn.functional as F

SIZES = (512, 1024, 2048)  # positions attended over; a short sentence stays on the small, fast graph


class TooLong(RuntimeError):
    """The sentence needs more positions than the largest size; use the plain model for it."""


class Graph(torch.nn.Module):
    def __init__(self, base, batch: int = 1):
        super().__init__()
        c = base.config
        self.base, self.batch = base, batch
        self.heads, self.head = c.num_attention_heads, c.hidden_size // c.num_attention_heads
        self.kv = c.num_key_value_heads
        shape = (c.num_hidden_layers, batch, self.kv, SIZES[-1], self.head)
        self.k = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
        self.v = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
        theta = getattr(c, "rope_theta", None) or c.rope_parameters["rope_theta"]
        inverse = 1.0 / theta ** (torch.arange(0, self.head, 2, device="cuda").float() / self.head)
        angles = torch.arange(SIZES[-1], device="cuda").float()[:, None] * inverse[None]
        angles = torch.cat([angles, angles], -1)
        self.cos, self.sin = angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)
        # the graphs read their inputs from these fixed tensors
        self.x = torch.zeros(batch, 1, c.hidden_size, device="cuda", dtype=torch.bfloat16)
        self.pos = torch.zeros(1, device="cuda", dtype=torch.long)
        self.mask = torch.zeros(1, 1, 1, SIZES[-1], device="cuda", dtype=torch.bool)
        self.position = 0
        self.graphs = {}  # size -> (graph, its output tensor)

    def _step(self, size):
        x, b = self.x, self.batch
        cos = self.cos.index_select(0, self.pos)[None]
        sin = self.sin.index_select(0, self.pos)[None]
        self.mask.index_fill_(3, self.pos, True)
        mask = self.mask[..., :size]

        def rotate(t):
            first, second = t.chunk(2, -1)
            return t * cos + torch.cat([-second, first], -1) * sin

        for i, layer in enumerate(self.base.layers):
            attention = layer.self_attn
            h = layer.input_layernorm(x)
            q = rotate(attention.q_proj(h).view(b, 1, self.heads, self.head).transpose(1, 2))
            k = rotate(attention.k_proj(h).view(b, 1, self.kv, self.head).transpose(1, 2))
            v = attention.v_proj(h).view(b, 1, self.kv, self.head).transpose(1, 2)
            self.k[i].index_copy_(2, self.pos, k)
            self.v[i].index_copy_(2, self.pos, v)
            repeat = self.heads // self.kv
            keys = self.k[i][:, :, :size].repeat_interleave(repeat, 1)
            values = self.v[i][:, :, :size].repeat_interleave(repeat, 1)
            out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
            x = x + attention.o_proj(out.transpose(1, 2).reshape(b, 1, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.base.norm(x)

    def _record(self, size):
        # the warm-up runs write the current token at the current position again, which changes nothing
        for _ in range(3):
            self._step(size)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self._step(size)
        self.graphs[size] = graph, out

    def get_input_embeddings(self):
        return self.base.get_input_embeddings()

    def forward(self, inputs_embeds, past_key_values=None, use_cache=True):
        """One token per row. past_key_values=None starts a new utterance."""
        if past_key_values is None:
            self.position = 0
            self.mask.zero_()
        if self.position >= SIZES[-1]:
            raise TooLong(f"longer than {SIZES[-1]} positions")
        assert inputs_embeds.shape == self.x.shape, "one token per row, and the batch size given to Graph"
        self.x.copy_(inputs_embeds)
        self.pos.fill_(self.position)
        size = next(s for s in SIZES if self.position < s)
        self.position += 1
        if size not in self.graphs:
            self._record(size)
        graph, out = self.graphs[size]
        graph.replay()
        return SimpleNamespace(last_hidden_state=out, past_key_values=self)
