"""Reference for the Marian core of IRIS, made with Hugging Face transformers and PyTorch – only in CI, never in the
program. The C# core must repeat what this script writes.

  tiny OUT_DIR [--labels]             a small random Marian model with own tiny SentencePiece models (invented texts);
                                      with --labels its vocabulary has target labels >>ces<< and >>slk<< (multilingual)
  download REPO OUT_DIR [--revision R] a Marian model from Hugging Face; refuses a model whose licence is not one of
                                      LICENSES (Apache-2.0, CC BY 4.0, MIT)
  convert MODEL_DIR OUT.iris [--target-token '>>ces<<'] [--pair ru-cs]
                                      a Marian model → the IRIS model file (own tensor names, provenance, checksums); a
                                      model the core cannot run is refused with what differs
  reference MODEL_DIR OUT.json [--set tiny|opus] [--count N] [--target-token T] [--via DIR [--via-token T]]
                                      greedy and beam outputs of transformers for invented sentences (with a target
                                      token: transformers translates "T sentence", the JSON keeps the plain sentence and
                                      the ids with the label first – the core puts the label first by itself)
  translate MODEL_DIR IN.txt OUT.txt [--target-token T] [--beams N] [--batch N]
                                      a test set line by line with transformers (float32, batches), for measuring
  learning MODEL_DIR ADAPTER.iris OUT.json [--count N]
                                      F3: a random low-rank adapter (queries and values of every attention) and, for
                                      pairs of invented sentences, the loss and its gradient as PyTorch computes them
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iris_file  # noqa: E402
import sentences as invented  # noqa: E402

SOURCE_FILE = "iris-source.json"
# licences that allow private and commercial use without fees (anything else is refused on download)
LICENSES = {"apache-2.0", "cc-by-4.0", "mit"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def notice(message: str) -> None:
    print(f"::notice title=reference::{message}", flush=True)


def load_model(model_dir: Path):
    """The model in float32 whatever the checkpoint holds (some are float16): the IRIS core computes in float32."""
    import torch
    from transformers import MarianMTModel

    return MarianMTModel.from_pretrained(model_dir, attn_implementation="eager", dtype=torch.float32).eval()


def labelled(tokenizer, text: str, target_token):
    """The source ids of a text as transformers makes them, with the target label first when the model needs one –
    checked to be the label's id followed by the ids of the plain text (what the IRIS core does)."""
    if not target_token:
        return tokenizer(text, return_tensors="pt")
    encoded = tokenizer(f"{target_token} {text}", return_tensors="pt")
    ids = encoded["input_ids"][0].tolist()
    plain = tokenizer(text)["input_ids"]
    label = tokenizer.convert_tokens_to_ids(target_token)
    if ids != [label] + plain:
        raise SystemExit(f"the source of {target_token} {text!r} is {ids}, not the label {label} followed by {plain} – "
                         f"the core could not repeat it")
    return encoded


# ---------------------------------------------------------------------------------------------------- tiny model
TINY_EN = ("the film premiere festival director actor actress series season episode trailer review story world city night "
           "first new great dark light summer winter studio release cinema audience critics award prize best house river "
           "road music camera ticket evening morning friend letter").split()
TINY_SK = ("film premiéra festival režisér herec herečka seriál séria epizóda ukážka recenzia príbeh svet mesto noc prvý "
           "nový veľký tmavý svetlo leto zima štúdio uvedenie kino diváci kritici cena najlepší dom rieka cesta hudba "
           "kamera lístok večer ráno priateľ list").split()


def tiny_texts() -> list:
    """Texts for the tiny model: invented sentences and tricky cases for the tokenizer."""
    import random
    r = random.Random(11)
    texts = []
    for _ in range(40):
        words = [r.choice(TINY_EN) for _ in range(r.randint(1, 12))]
        text = " ".join(words)
        texts.append(text[0].upper() + text[1:] + r.choice([".", "!", "?", ",", " (2026).", ""]))
    texts += ["", "a", "   ", "Unknown 漢字 and Ελληνικά", "The film </s> the end", "<unk> before <pad>",
              ">>slk<< the film is new", "Fullｗidth ＡＢＣ and ﬁ", "night " * 20]
    return texts


def make_tiny(out: Path, labels: bool = False) -> None:
    import sentencepiece as spm
    import torch
    from transformers import GenerationConfig, MarianConfig, MarianMTModel, MarianTokenizer

    out.mkdir(parents=True, exist_ok=True)
    work = out / "spm"
    work.mkdir(exist_ok=True)
    import random
    r = random.Random(5)
    for name, words in (("source", TINY_EN), ("target", TINY_SK)):
        corpus = work / f"{name}.txt"
        corpus.write_text("\n".join(" ".join(r.choice(words) for _ in range(r.randint(3, 12))) for _ in range(2000)),
                          encoding="utf-8")
        spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(work / name), model_type="unigram",
                                       vocab_size=64, character_coverage=1.0, normalization_rule_name="nmt_nfkc",
                                       hard_vocab_limit=False)
    pieces = ["</s>", "<unk>"] + ([">>ces<<", ">>slk<<"] if labels else [])
    for name in ("source", "target"):
        sp = spm.SentencePieceProcessor(model_file=str(work / f"{name}.model"))
        for i in range(sp.get_piece_size()):
            p = sp.id_to_piece(i)
            if p not in ("<unk>", "<s>", "</s>") and p not in pieces:
                pieces.append(p)
    pieces.append("<pad>")
    vocab = {p: i for i, p in enumerate(pieces)}
    (work / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    tokenizer = MarianTokenizer(str(work / "source.model"), str(work / "target.model"), str(work / "vocab.json"),
                                source_lang="en", target_lang="sk")
    tokenizer.save_pretrained(out)

    eos, unk, pad = 0, 1, len(pieces) - 1
    config = MarianConfig(vocab_size=len(pieces), d_model=16, encoder_layers=2, decoder_layers=2,
                          encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=32, decoder_ffn_dim=32,
                          max_position_embeddings=64, activation_function="swish", scale_embedding=True,
                          pad_token_id=pad, eos_token_id=eos, decoder_start_token_id=pad, forced_eos_token_id=eos,
                          share_encoder_decoder_embeddings=True)
    torch.manual_seed(1234)
    model = MarianMTModel(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "embed_positions" in name:
                continue
            if name.endswith("layer_norm.weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith(".bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_((0.6 if "shared" in name else 0.3) * torch.randn_like(p))
        bias = torch.randn(1, len(pieces))
        bias[0, eos] = 0
        model.final_logits_bias.copy_(bias)
        # the end of sentence should win in about 15 % of the steps, so that translations end at different lengths
        gaps = []
        for text in tiny_texts()[:20]:
            encoded = tokenizer(text, return_tensors="pt")
            sequence = [pad]
            for _ in range(8):
                logits = model(**encoded, decoder_input_ids=torch.tensor([sequence])).logits[0, -1].clone()
                logits[pad] = -math.inf
                eos_logit = float(logits[eos])
                logits[eos] = -math.inf
                best = int(logits.argmax())
                gaps.append(float(logits[best]) - eos_logit)
                sequence.append(best)
        model.final_logits_bias[0, eos] = float(np.quantile(gaps, 0.15))
    # settings that differ from OPUS-MT, so that more of the search is checked
    model.generation_config = GenerationConfig(num_beams=4, max_length=24, bad_words_ids=[[pad]], forced_eos_token_id=eos,
                                               decoder_start_token_id=pad, pad_token_id=pad, eos_token_id=eos,
                                               length_penalty=0.8, renormalize_logits=True)
    model.save_pretrained(out)
    (out / SOURCE_FILE).write_text(json.dumps({
        "repo": "tiny random Marian model (tools/reference/marian_reference.py tiny)",
        "license": "apache-2.0", "revision": "seed 1234",
        "files": {f.name: sha256(f) for f in sorted(out.iterdir()) if f.is_file() and f.name != SOURCE_FILE},
    }, indent=1), encoding="utf-8")
    notice(f"tiny model: vocabulary {len(pieces)}{' with target labels' if labels else ''}, d_model 16, 2+2 layers")


# ---------------------------------------------------------------------------------------------------- download
def download(repo: str, out: Path, revision: str) -> None:
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(repo, revision=revision)
    card = info.card_data.to_dict() if info.card_data else {}
    license_ = card.get("license")
    licenses = [str(x).lower() for x in (license_ if isinstance(license_, list) else [license_])]
    allowed = [x for x in licenses if x in LICENSES]
    if len(licenses) != 1 or not allowed:
        raise SystemExit(f"{repo}@{info.sha}: licence {license_!r} is not one of {sorted(LICENSES)} – the model is not used")
    files = [s.rfilename for s in info.siblings]
    weights = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
    wanted = ["config.json", "generation_config.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
              "source.spm", "target.spm", "README.md", weights]
    snapshot_download(repo, revision=info.sha, allow_patterns=[f for f in wanted if f in files], local_dir=out)
    (out / SOURCE_FILE).write_text(json.dumps({
        "repo": repo, "revision": info.sha, "license": allowed[0],
        "url": f"https://huggingface.co/{repo}/tree/{info.sha}",
        "files": {f: sha256(out / f) for f in wanted if (out / f).exists()},
    }, indent=1), encoding="utf-8")
    pinned = "" if revision == info.sha else f" – NOT PINNED (asked for {revision!r}): pin {info.sha} in models.json"
    notice(f"{repo} revision {info.sha} (licence {license_}), weights {weights}{pinned}")
    card_notes(repo, out / "README.md")


def card_notes(repo: str, readme: Path) -> None:
    """The parts of the model card about authors, citation and acknowledgements, into the log (for NOTICE.txt)."""
    if not readme.exists():
        return
    text = readme.read_text(encoding="utf-8", errors="replace")
    keep = ("cit", "author", "acknowledg", "licen", "contact", "developed", "usage", "how to", "language token")
    print(f"::group::model card of {repo}: authors, citation, licence, usage")
    section = None
    for line in text.splitlines():
        if line.startswith("#"):
            section = line.lower()
        if section and any(k in section for k in keep):
            print(line)
    print("::endgroup::", flush=True)


# ---------------------------------------------------------------------------------------------------- convert
def positions(count: int, dim: int) -> np.ndarray:
    """The sinusoidal table of Marian computed with libm (math.sin/cos) – as the C# core computes it."""
    table = np.zeros((count, dim), dtype=np.float32)
    sines = (dim + 1) // 2
    for pos in range(count):
        for k in range(sines):
            table[pos, k] = math.sin(pos / math.pow(10000, 2.0 * k / dim))
        for k in range(dim // 2):
            table[pos, sines + k] = math.cos(pos / math.pow(10000, 2.0 * k / dim))
    return table


def effective_generation(model):
    from transformers import GenerationConfig

    gc = model.generation_config
    defaults = GenerationConfig._get_default_generation_params()

    def get(key):
        value = getattr(gc, key, None)
        return defaults.get(key) if value is None else value

    unsupported = {"do_sample": False, "num_beam_groups": 1, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0,
                   "encoder_no_repeat_ngram_size": 0, "min_length": 0, "min_new_tokens": None, "suppress_tokens": None,
                   "begin_suppress_tokens": None, "exponential_decay_length_penalty": None, "forced_bos_token_id": None,
                   "sequence_bias": None, "remove_invalid_values": False, "diversity_penalty": 0.0,
                   "encoder_repetition_penalty": 1.0}
    for key, neutral in unsupported.items():
        value = get(key)
        if value is not None and value != neutral:
            raise SystemExit(f"generation setting {key}={value!r} is not supported by the IRIS core")
    eos = gc.eos_token_id if gc.eos_token_id is not None else model.config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    if len(eos) != 1:
        raise SystemExit(f"several end-of-sentence tokens {eos} are not supported")
    bad = []
    for seq in get("bad_words_ids") or []:
        if len(seq) != 1:
            raise SystemExit(f"bad word sequences longer than one token are not supported: {seq}")
        if seq[0] not in eos:
            bad.append(int(seq[0]))
    forced = get("forced_eos_token_id")
    forced = [] if forced is None else (forced if isinstance(forced, list) else [forced])
    start = gc.decoder_start_token_id if gc.decoder_start_token_id is not None else model.config.decoder_start_token_id
    early = get("early_stopping")
    return {
        "num_beams": int(get("num_beams")), "max_length": int(get("max_length")),
        "length_penalty": float(get("length_penalty")), "early_stopping": early if early == "never" else bool(early),
        "bad_tokens": bad, "forced_eos": [int(x) for x in forced], "renormalize": gc.renormalize_logits is True,
    }, int(eos[0]), int(start)


def architecture(model, tokenizer) -> tuple:
    """What the model is (for the log and the report) and what of it the IRIS core cannot run (empty when all is well).
    The core has one vocabulary for source and target, one token matrix for encoder, decoder and output layer, Marian's
    post-norm layers (LayerNorm after each residual), sinusoidal positions and no LayerNorm of the embeddings."""
    import torch

    c = model.config
    m = model.model
    shared = getattr(m, "shared", None)
    enc = m.encoder.embed_tokens.weight
    dec = m.decoder.embed_tokens.weight
    head = model.lm_head.weight

    def same(a, b) -> bool:
        return a is not None and b is not None and a.shape == b.shape and bool(torch.equal(a, b))

    def shape(t) -> list:
        return list(t.shape) if t is not None else None

    facts = {
        "model_type": c.model_type, "d_model": c.d_model, "encoder_layers": c.encoder_layers,
        "decoder_layers": c.decoder_layers, "encoder_heads": c.encoder_attention_heads,
        "decoder_heads": c.decoder_attention_heads, "encoder_ffn": c.encoder_ffn_dim, "decoder_ffn": c.decoder_ffn_dim,
        "vocab_size": c.vocab_size, "decoder_vocab_size": getattr(c, "decoder_vocab_size", None),
        "vocab_json_entries": len(tokenizer.encoder), "activation": c.activation_function,
        "scale_embedding": c.scale_embedding, "max_positions": c.max_position_embeddings,
        "share_encoder_decoder_embeddings": c.share_encoder_decoder_embeddings,
        "tie_word_embeddings": getattr(c, "tie_word_embeddings", None),
        "tokenizer_separate_vocabs": bool(getattr(tokenizer, "separate_vocabs", False)),
        "embeddings": {"shared": shape(shared.weight) if shared is not None else None, "encoder": shape(enc),
                       "decoder": shape(dec), "lm_head": shape(head)},
        "encoder_decoder_tokens_tied": same(enc, dec), "lm_head_tied": same(head, dec),
        "pad_id": c.pad_token_id, "eos_id": c.eos_token_id, "decoder_start_id": c.decoder_start_token_id,
    }
    for key in ("normalize_before", "normalize_embedding", "add_final_layer_norm", "layernorm_embedding",
                "static_position_embeddings", "add_bias_logits", "scale_attention"):
        if hasattr(c, key):
            facts[key] = getattr(c, key)

    problems = []
    if not c.share_encoder_decoder_embeddings:
        problems.append("config.share_encoder_decoder_embeddings is false: encoder and decoder have their own token "
                        f"matrices (encoder {shape(enc)}, decoder {shape(dec)})")
    if facts["decoder_vocab_size"] not in (None, c.vocab_size):
        problems.append(f"config.decoder_vocab_size {facts['decoder_vocab_size']} differs from vocab_size {c.vocab_size}: "
                        f"a separate target vocabulary")
    if facts["tokenizer_separate_vocabs"]:
        problems.append("the tokenizer has separate_vocabs=true: vocab.json for the source and target_vocab.json for the "
                        "target")
    if not same(enc, dec):
        problems.append(f"the encoder token matrix {shape(enc)} is not the decoder's {shape(dec)}")
    if not same(head, dec):
        difference = float((head - dec).abs().max()) if head.shape == dec.shape else None
        problems.append(f"the output layer lm_head.weight {shape(head)} is not tied to the decoder token matrix "
                        f"{shape(dec)} (tie_word_embeddings={facts['tie_word_embeddings']}, largest difference "
                        f"{difference})")
    if c.activation_function not in ("swish", "silu", "relu"):
        problems.append(f"activation {c.activation_function} (the core has swish/silu and relu)")
    for key in ("normalize_before", "normalize_embedding", "add_final_layer_norm", "layernorm_embedding"):
        if facts.get(key):
            problems.append(f"config.{key} is true (the core has post-norm layers without a LayerNorm of the "
                            f"embeddings and without a final LayerNorm)")
    return facts, problems


def convert(model_dir: Path, out: Path, target_token: str = None, pair: str = None) -> None:
    import torch
    import transformers
    from transformers import MarianTokenizer

    model = load_model(model_dir)
    tokenizer = MarianTokenizer.from_pretrained(model_dir)
    c = model.config
    source = json.loads((Path(model_dir) / SOURCE_FILE).read_text(encoding="utf-8"))
    facts, problems = architecture(model, tokenizer)
    raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    facts["checkpoint_dtype"] = raw.get("dtype") or raw.get("torch_dtype")
    print(f"::group::architecture of {source.get('repo')}\n{json.dumps(facts, indent=1)}\n::endgroup::", flush=True)
    notice(f"{source.get('repo')}: d_model {c.d_model}, layers {c.encoder_layers}+{c.decoder_layers}, heads "
           f"{c.encoder_attention_heads}, ffn {c.encoder_ffn_dim}, vocabulary {c.vocab_size} "
           f"({'shared' if facts['encoder_decoder_tokens_tied'] else 'NOT shared'}), output layer "
           f"{'tied' if facts['lm_head_tied'] else 'NOT tied'}, activation {c.activation_function}, checkpoint "
           f"{facts['checkpoint_dtype']}")
    if problems:
        raise SystemExit(f"{source.get('repo')}: the IRIS core cannot run this model – " + "; ".join(problems))
    m = model.model
    shared = m.shared.weight

    state = model.state_dict()
    used = set()
    tensors = {}

    def take(hf: str, own: str):
        tensors[own] = state[hf].detach().float().numpy()
        used.add(hf)

    tensors["embed"] = shared.detach().float().numpy()
    used.update(k for k in state if k.endswith("embed_tokens.weight") or k in ("model.shared.weight", "lm_head.weight"))
    tensors["out.bias"] = model.final_logits_bias.detach().float().numpy().reshape(-1)
    used.add("final_logits_bias")
    eps = set()
    for side, layers, n in (("encoder", "enc", c.encoder_layers), ("decoder", "dec", c.decoder_layers)):
        for i in range(n):
            p = f"model.{side}.layers.{i}"
            blocks = [("self_attn", "attn" if side == "encoder" else "self")]
            if side == "decoder":
                blocks.append(("encoder_attn", "cross"))
            for hf_block, own_block in blocks:
                for proj, short in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("out_proj", "o")):
                    take(f"{p}.{hf_block}.{proj}.weight", f"{layers}.{i}.{own_block}.{short}.w")
                    take(f"{p}.{hf_block}.{proj}.bias", f"{layers}.{i}.{own_block}.{short}.b")
                take(f"{p}.{hf_block}_layer_norm.weight", f"{layers}.{i}.{own_block}.ln.g")
                take(f"{p}.{hf_block}_layer_norm.bias", f"{layers}.{i}.{own_block}.ln.b")
            for k in (1, 2):
                take(f"{p}.fc{k}.weight", f"{layers}.{i}.ffn.{k}.w")
                take(f"{p}.fc{k}.bias", f"{layers}.{i}.ffn.{k}.b")
            take(f"{p}.final_layer_norm.weight", f"{layers}.{i}.ffn.ln.g")
            take(f"{p}.final_layer_norm.bias", f"{layers}.{i}.ffn.ln.b")
        layer = getattr(m, side).layers[0]
        eps.update({layer.self_attn_layer_norm.eps, layer.final_layer_norm.eps})

    # the positions are computed by the core, not stored: check that the formula gives the reference's table
    own = positions(c.max_position_embeddings, c.d_model)
    for side in ("encoder", "decoder"):
        key = f"model.{side}.embed_positions.weight"
        table = getattr(m, side).embed_positions.weight.detach().float().numpy()
        used.add(key)
        # within one unit in the last place of float32 (an absolute bound would let small values differ widely)
        ulp = np.spacing(np.maximum(np.abs(table), np.abs(own)))
        if not np.all(np.abs(table - own) <= ulp):
            worst = float(np.max(np.abs(table - own) / ulp))
            raise SystemExit(f"{side} positions differ from the formula of the core by up to {worst:.1f} ulp")
    unknown = sorted(k for k in state if k not in used)
    if unknown:
        shapes = ", ".join(f"{k} {list(state[k].shape)}" for k in unknown[:20])
        raise SystemExit(f"{len(unknown)} weights the core does not know: {shapes}")
    if len(eps) != 1:
        raise SystemExit(f"different LayerNorm epsilons: {eps}")

    generation, eos, start = effective_generation(model)
    vocab_path = Path(model_dir) / "vocab.json"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    if max(vocab.values()) >= c.vocab_size:
        raise SystemExit(f"the vocabulary has ids up to {max(vocab.values())}, the model only {c.vocab_size} token vectors")
    specials = {}
    for token in list(tokenizer.all_special_tokens) + list(tokenizer.added_tokens_encoder):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and (token_id != tokenizer.unk_token_id or token == tokenizer.unk_token):
            specials[str(token)] = int(token_id)
    labels = sorted(k for k in vocab if k.startswith(">>") and k.endswith("<<"))
    if target_token:
        if target_token not in vocab or vocab[target_token] == tokenizer.unk_token_id:
            raise SystemExit(f"the target label {target_token} is not in the vocabulary (labels of the model: "
                             f"{', '.join(labels) or 'none'})")
        if tokenizer.convert_tokens_to_ids(target_token) != vocab[target_token]:
            raise SystemExit(f"the tokenizer gives {target_token} the id {tokenizer.convert_tokens_to_ids(target_token)}, "
                             f"the vocabulary {vocab[target_token]}")
        specials[target_token] = int(vocab[target_token])
    elif len(labels) > 1:
        print(f"::warning title=convert::the model has target labels {', '.join(labels)} but no --target-token was given",
              flush=True)
    config = {
        "d_model": c.d_model, "encoder_layers": c.encoder_layers, "decoder_layers": c.decoder_layers,
        "encoder_heads": c.encoder_attention_heads, "decoder_heads": c.decoder_attention_heads,
        "encoder_ffn": c.encoder_ffn_dim, "decoder_ffn": c.decoder_ffn_dim, "vocab_size": c.vocab_size,
        "max_positions": c.max_position_embeddings, "activation": c.activation_function,
        "scale_embedding": bool(c.scale_embedding), "layer_norm_eps": float(eps.pop()),
        "pad_id": int(c.pad_token_id), "eos_id": eos, "unk_id": int(tokenizer.unk_token_id), "decoder_start_id": start,
        "special_tokens": specials, "generation": generation,
    }
    if target_token:
        config["target_token"] = target_token
    if pair:
        config["pair"] = pair
    # no dates and no versions of tools: the same revision always gives the same file, byte for byte – adapters (F3) know
    # their model by its SHA-256 (the versions are in requirements.txt and requirements-torch.txt)
    provenance = dict(source, converter="tools/reference/marian_reference.py")
    spm_files = [Path(f) for f in tokenizer.spm_files]
    blobs = {"source.spm": spm_files[0].read_bytes(), "target.spm": spm_files[1].read_bytes(),
             "vocab.json": vocab_path.read_bytes()}
    iris_file.write(out, "marian", config, provenance, tensors, blobs)
    params = sum(t.size for t in tensors.values())
    label = f", target label {target_token} = {specials[target_token]}" if target_token else ""
    notice(f"converted {source.get('repo')} → {out.name}: {params:,} parameters, {len(tensors)} tensors, "
           f"{out.stat().st_size / 1e6:.1f} MB, SHA-256 {sha256(out)[:16]}…{label}, generation {json.dumps(generation)}")


# ---------------------------------------------------------------------------------------------------- reference
def reference(model_dir: Path, out: Path, texts: list, target_token: str = None) -> None:
    import torch
    import transformers
    from transformers import MarianTokenizer

    torch.manual_seed(0)
    model = load_model(model_dir)
    tokenizer = MarianTokenizer.from_pretrained(model_dir)
    generation, eos, start = effective_generation(model)
    beams = generation["num_beams"] if generation["num_beams"] > 1 else 4
    pad = model.config.pad_token_id

    def generated(sequence):
        ids = sequence.tolist()[1:]
        while ids and ids[-1] == pad:
            ids.pop()
        return ids

    def text_of(ids):
        return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    items = []
    lengths = []
    for text in texts:
        encoded = labelled(tokenizer, text, target_token)
        with torch.no_grad():
            greedy = generated(model.generate(**encoded, num_beams=1, do_sample=False)[0])
            found = model.generate(**encoded, num_beams=beams, do_sample=False, num_return_sequences=1,
                                   return_dict_in_generate=True, output_scores=True)
            beam = generated(found.sequences[0])
            logits = model(**encoded, decoder_input_ids=torch.tensor([[start]])).logits[0, -1]
            top = torch.topk(logits, 10)
        lengths.append(len(beam))
        items.append({
            "text": text, "source": encoded["input_ids"][0].tolist(),
            "greedy": greedy, "greedy_text": text_of(greedy),
            "beam": beam, "beam_text": text_of(beam), "beam_score": float(found.sequences_scores[0]),
            "first_step": [[int(i), float(v)] for v, i in zip(top.values.tolist(), top.indices.tolist())],
        })
    source = json.loads((Path(model_dir) / SOURCE_FILE).read_text(encoding="utf-8"))
    data = {"format": 1, "beams": beams,
            "model": {"repo": source.get("repo"), "revision": source.get("revision"),
                      "transformers": transformers.__version__, "torch": torch.__version__,
                      "generation": generation},
            "sentences": items}
    if target_token:
        # the texts are plain, the source ids start with the label (the core puts it first by itself)
        data["model"]["target_token"] = target_token
        data["model"]["target_token_id"] = tokenizer.convert_tokens_to_ids(target_token)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")
    notice(f"reference {out.name}: {len(items)} sentences, {beams} beams, beam output length "
           f"{min(lengths)}–{max(lengths)} tokens (mean {sum(lengths) / len(lengths):.1f}), "
           f"greedy = beam in {sum(i['greedy'] == i['beam'] for i in items)} sentences")


# ---------------------------------------------------------------------------------------------------- learning (F3)
def learning(model_dir: Path, adapter_out: Path, out: Path, count: int) -> None:
    """The adapter is added by hand (W·x + scale·B·A·x on q_proj and v_proj) – no further library."""
    import torch
    import transformers
    from transformers import MarianTokenizer

    torch.manual_seed(0)
    model = load_model(model_dir)
    tokenizer = MarianTokenizer.from_pretrained(model_dir)
    for p in model.parameters():
        p.requires_grad_(False)
    c = model.config
    rank, alpha, smoothing = 4, 8.0, 0.1
    scale = alpha / rank
    generator = torch.Generator().manual_seed(1)
    layers = {}
    for side, own, n in (("encoder", "enc", c.encoder_layers), ("decoder", "dec", c.decoder_layers)):
        for i in range(n):
            layer = getattr(model.model, side).layers[i]
            blocks = [("self_attn", "attn" if side == "encoder" else "self")]
            if side == "decoder":
                blocks.append(("encoder_attn", "cross"))
            for hf_block, own_block in blocks:
                for proj, short in (("q_proj", "q"), ("v_proj", "v")):
                    linear = getattr(getattr(layer, hf_block), proj)
                    a = (torch.rand(rank, linear.in_features, generator=generator) * 2 - 1) / math.sqrt(linear.in_features)
                    b = (torch.rand(linear.out_features, rank, generator=generator) * 2 - 1) * 0.02
                    a.requires_grad_(True)
                    b.requires_grad_(True)
                    name = f"{own}.{i}.{own_block}.{short}"
                    layers[name] = (a, b)
                    linear.register_forward_hook(
                        lambda module, inputs, output, a=a, b=b: output + scale * (inputs[0] @ a.T) @ b.T)

    texts = invented.sentences(count)
    targets = translated(model_dir, texts)
    # half of the pairs get the translation of another sentence: a large loss, so every part of the gradient counts
    pairs = [(texts[i], targets[i] if i % 2 == 0 else targets[(i + 1) % len(texts)]) for i in range(len(texts))]
    start = int(c.decoder_start_token_id)
    items = []
    total = 0.0
    for source, target in pairs:
        encoded = tokenizer(source, text_target=target, return_tensors="pt")
        labels = encoded["labels"][0]
        decoder_input = torch.cat([torch.tensor([start]), labels[:-1]]).unsqueeze(0)
        logits = model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"],
                       decoder_input_ids=decoder_input).logits[0].float()
        logp = torch.log_softmax(logits, dim=-1)
        loss = (-(1 - smoothing) * logp.gather(1, labels.unsqueeze(1)).squeeze(1) - smoothing * logp.mean(dim=1)).sum()
        loss.backward()
        total += float(loss)
        items.append({"source": source, "target": target, "source_ids": encoded["input_ids"][0].tolist(),
                      "target_ids": labels.tolist(), "loss": float(loss)})

    gradients = {}
    probe = torch.Generator().manual_seed(2)
    for name, (a, b) in layers.items():
        entry = {}
        for key, value in (("a", a), ("b", b)):
            g = value.grad.detach().reshape(-1)
            picks = torch.randint(0, g.numel(), (8,), generator=probe).tolist()
            entry[key + "_norm"] = float(g.norm())
            entry[key + "_values"] = [[int(i), float(g[i])] for i in picks]
        gradients[name] = entry

    tensors = {}
    for name, (a, b) in layers.items():
        tensors[name + ".lora_a"] = a.detach().numpy()
        tensors[name + ".lora_b"] = b.detach().numpy()
    config = {"rank": rank, "alpha": alpha, "base_sha256": "reference", "layers": sorted(layers)}
    iris_file.write(adapter_out, "iris-adapter", config, {"source": "random adapter of the reference"},
                    {k: tensors[k] for k in sorted(tensors)}, {})
    source = json.loads((Path(model_dir) / SOURCE_FILE).read_text(encoding="utf-8"))
    data = {"format": 1, "label_smoothing": smoothing,
            "model": {"repo": source.get("repo"), "revision": source.get("revision"),
                      "transformers": transformers.__version__, "torch": torch.__version__},
            "pairs": items, "gradients": gradients}
    out.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")
    notice(f"learning reference {out.name}: {len(items)} pairs, loss {total:.3f}, {len(layers)} adapted layers, rank {rank}")


def translated(model_dir: Path, texts: list, target_token: str = None) -> list:
    """Texts translated by a model (greedy, as transformers does it) – invented sentences in another language."""
    import torch
    from transformers import MarianTokenizer

    model = load_model(model_dir)
    tokenizer = MarianTokenizer.from_pretrained(model_dir)
    result = []
    for text in texts:
        with torch.no_grad():
            ids = model.generate(**labelled(tokenizer, text, target_token), num_beams=1, do_sample=False)[0]
        result.append(tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False))
    return result


def translate_file(model_dir: Path, source: Path, out: Path, target_token: str, beams: int, batch: int) -> None:
    """A test set (one sentence per line) translated by transformers in float32 – in batches of similar length, for
    measuring (the preliminary quality of a model before the IRIS core runs it, and its float32 reference)."""
    import time

    import torch
    from transformers import MarianTokenizer

    model = load_model(model_dir)
    tokenizer = MarianTokenizer.from_pretrained(model_dir)
    generation, _, _ = effective_generation(model)
    beams = beams or generation["num_beams"]
    lines = source.read_text(encoding="utf-8").splitlines()
    texts = [f"{target_token} {line}" if target_token else line for line in lines]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    result = [""] * len(texts)
    start = time.perf_counter()
    for at in range(0, len(order), batch):
        chosen = order[at:at + batch]
        encoded = tokenizer([texts[i] for i in chosen], return_tensors="pt", padding=True)
        with torch.no_grad():
            found = model.generate(**encoded, num_beams=beams, do_sample=False)
        for i, ids in zip(chosen, found):
            result[i] = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).replace("\n", " ")
    seconds = time.perf_counter() - start
    out.write_text("\n".join(result) + "\n", encoding="utf-8")
    print(f"transformers: {len(lines)} sentences, {'greedy' if beams == 1 else f'beam {beams}'}, batches of {batch}, "
          f"{torch.get_num_threads()} threads, {seconds:.0f} s, {seconds / max(len(lines), 1):.3f} s per sentence", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    tn = commands.add_parser("tiny")
    tn.add_argument("out", type=Path)
    tn.add_argument("--labels", action="store_true")
    d = commands.add_parser("download")
    d.add_argument("repo")
    d.add_argument("out", type=Path)
    d.add_argument("--revision", default="main")
    c = commands.add_parser("convert")
    c.add_argument("model", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--target-token", help="the label of the target language a multilingual model needs, e.g. >>ces<<")
    c.add_argument("--pair", help="the direction of the pack, e.g. ru-cs")
    t = commands.add_parser("translate")
    t.add_argument("model", type=Path)
    t.add_argument("source", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--target-token")
    t.add_argument("--beams", type=int, help="default: the model's")
    t.add_argument("--batch", type=int, default=16)
    r = commands.add_parser("reference")
    r.add_argument("model", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--set", choices=["tiny", "opus"], default="opus")
    r.add_argument("--count", type=int, default=500)
    r.add_argument("--via", type=Path, help="a model (e.g. en-sk) that first translates the invented English sentences "
                                             "into the source language of the checked model (e.g. sk-en)")
    r.add_argument("--target-token", help="the label of the target language of the checked model, e.g. >>ces<<")
    r.add_argument("--via-token", help="the label of the target language of the --via model")
    lr = commands.add_parser("learning")
    lr.add_argument("model", type=Path)
    lr.add_argument("adapter", type=Path)
    lr.add_argument("out", type=Path)
    lr.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    if args.command == "tiny":
        make_tiny(args.out, args.labels)
    elif args.command == "download":
        download(args.repo, args.out, args.revision)
    elif args.command == "convert":
        convert(args.model, args.out, args.target_token, args.pair)
    elif args.command == "translate":
        translate_file(args.model, args.source, args.out, args.target_token, args.beams, args.batch)
    elif args.command == "learning":
        learning(args.model, args.adapter, args.out, args.count)
    else:
        texts = tiny_texts() if args.set == "tiny" else invented.sentences(args.count)
        if args.target_token:
            # a text with a label of its own is translated as it is by the core (no second label) – not compared here
            texts = [t for t in texts if not t.lstrip().startswith(">>")]
        if args.via:
            texts = translated(args.via, texts, args.via_token)
        reference(args.model, args.out, texts, args.target_token)


if __name__ == "__main__":
    main()
