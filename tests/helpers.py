"""Build tiny GGUF files with the official writer, so the reader is checked against it."""

import gguf
import numpy as np


def tiny(path, layers=4, experts=0, used=0, embed=64, heads=4, heads_kv=2, tied=False,
         attention=None, vocab=320):  # fmt: skip
    """A random llama-family model that llama.cpp can load. Returns the tensor byte sizes."""
    rng = np.random.default_rng(0)
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(layers)
    w.add_context_length(2048)
    w.add_embedding_length(embed)
    w.add_feed_forward_length(embed * 2)
    w.add_head_count(heads)
    w.add_head_count_kv(heads_kv)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(embed // heads)
    w.add_vocab_size(vocab)
    if experts:
        w.add_expert_count(experts)
        w.add_expert_used_count(used)
    tokens = [b"<unk>", b"<s>", b"</s>"] + [f"<0x{i:02X}>".encode() for i in range(256)]
    kinds = [2, 3, 3] + [6] * 256
    while len(tokens) < vocab:
        tokens.append(f"tok{len(tokens)}".encode())
        kinds.append(1)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * vocab)
    w.add_token_types(kinds)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)

    sizes = {}

    def add(name, *shape):
        t = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        sizes[name] = t.nbytes
        w.add_tensor(name, t)

    add("token_embd.weight", vocab, embed)
    add("output_norm.weight", embed)
    if not tied:
        add("output.weight", vocab, embed)
    head = embed // heads
    for i in range(layers):
        b = f"blk.{i}."
        if attention is None or i in attention:
            add(b + "attn_norm.weight", embed)
            add(b + "attn_q.weight", embed, embed)
            add(b + "attn_k.weight", head * heads_kv, embed)
            add(b + "attn_v.weight", head * heads_kv, embed)
            add(b + "attn_output.weight", embed, embed)
        add(b + "ffn_norm.weight", embed)
        if experts:
            add(b + "ffn_gate_inp.weight", experts, embed)
            for part, shape in (
                ("gate", (experts, embed * 2, embed)),
                ("down", (experts, embed, embed * 2)),
                ("up", (experts, embed * 2, embed)),
            ):
                add(b + f"ffn_{part}_exps.weight", *shape)
        else:
            add(b + "ffn_gate.weight", embed * 2, embed)
            add(b + "ffn_down.weight", embed, embed * 2)
            add(b + "ffn_up.weight", embed * 2, embed)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return sizes
