"""Adapter that lets an Ankh encoder replace the ESM-2 backbone in the protein language model comparison.

AnkhBackbone wraps an Ankh model behind the interface that the rest of the code reads from ESM
(embed_dim, padding index, token embeddings, forward with repr_layers). Token ids from the ESM
alphabet are mapped to Ankh tokenizer ids. The module always stays in evaluation mode, so no
dropout is applied.
"""
import torch, torch.nn as nn, esm, ankh

SPECIAL = {"<mask>": "<extra_id_0>", "<cls>": "<extra_id_1>"}

class AnkhBackbone(nn.Module):
    def __init__(self, model, tokenizer, alphabet):
        super().__init__()
        self.model = model
        self.embed_dim = model.config.d_model
        self.num_layers = 0  # the key under which Net reads the representations
        self.pad_idx = alphabet.padding_idx
        self.unk_id = tokenizer.unk_token_id
        ids = []
        for t in alphabet.all_toks:
            if t in SPECIAL: i = tokenizer.convert_tokens_to_ids(SPECIAL[t])
            elif t == "<pad>": i = tokenizer.pad_token_id
            elif t == "<eos>": i = tokenizer.eos_token_id
            elif len(t) == 1 and t.isalpha(): i = tokenizer.convert_tokens_to_ids(t)
            else: i = tokenizer.unk_token_id
            ids.append(i)
        self.register_buffer("map", torch.tensor(ids, dtype=torch.long), persistent=False)

    def train(self, mode=True):
        return super().train(False)  # always evaluation mode (no dropout)

    def embed_tokens(self, tok):
        return self.model.get_input_embeddings()(self.map[tok])

    def forward(self, seq, repr_layers=None, **kw):
        out = self.model(input_ids=self.map[seq], attention_mask=(seq != self.pad_idx).long()).last_hidden_state
        return {"representations": {self.num_layers: out}}


def load_ankh(name):
    if name == "ankh_base": model, tok = ankh.load_base_model()
    elif name == "ankh_large": model, tok = ankh.load_large_model()
    else: raise ValueError(name)
    alphabet = esm.Alphabet.from_architecture("ESM-1b")
    return AnkhBackbone(model, tok, alphabet), alphabet


if __name__ == "__main__":
    lm, alpha = load_ankh("ankh_base")
    print("embed_dim", lm.embed_dim, "unk id", lm.unk_id)
    bad = [c for c in "ACDEFGHIKLMNPQRSTVWY" if lm.map[alpha.tok_to_idx[c]].item() == lm.unk_id]
    print("standard residues mapped to unk:", bad)
    print("cls, mask, eos, pad ->", [lm.map[i].item() for i in (alpha.cls_idx, alpha.mask_idx, alpha.eos_idx, alpha.padding_idx)])
    x = torch.randint(4, 24, (2, 198)); x[:, 0] = alpha.cls_idx; x[:, 181] = alpha.mask_idx
    with torch.no_grad():
        out = lm(x)["representations"][0]
    print("output shape", tuple(out.shape))
