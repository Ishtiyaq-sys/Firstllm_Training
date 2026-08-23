"""
visualize_attention.py — MiniGPT Transformer Explorer
Interactive educational dashboard showing every computation inside the model.
"""

import argparse, sys, time
from pathlib import Path
import torch, torch.nn.functional as F
from flask import Flask, jsonify, request, render_template_string

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

from main import GPTConfig, GPT, CharTokenizer, load_checkpoint

app   = Flask(__name__)
model = None; tokenizer = None; config = None; device = "cpu"
_ckpt_step = 0; _best_val = 0.0; _start_time = time.time()
_gen_count  = 0

# ── Deep Tracker ──────────────────────────────────────────────────────────────
class DeepTracker:
    def __init__(self, m):
        self.m = m; self.d = {}; self.h = []

    def _hook(self, name):
        def fn(module, inp, out):
            self.d[name] = out.detach().cpu()
        return fn

    def register(self):
        self.d.clear(); self.h.clear()
        m = self.m
        self.h.append(m.token_embedding.register_forward_hook(self._hook('tok_emb')))
        self.h.append(m.position_embedding.register_forward_hook(self._hook('pos_emb')))
        for i, blk in enumerate(m.blocks):
            self.h.append(blk.attn.q_proj.register_forward_hook(self._hook(f'b{i}_q')))
            self.h.append(blk.attn.k_proj.register_forward_hook(self._hook(f'b{i}_k')))
            self.h.append(blk.attn.v_proj.register_forward_hook(self._hook(f'b{i}_v')))
            self.h.append(blk.attn.attn_dropout.register_forward_hook(self._hook(f'b{i}_attn')))
            self.h.append(blk.attn.out_proj.register_forward_hook(self._hook(f'b{i}_attn_out')))
            self.h.append(blk.mlp.fc1.register_forward_hook(self._hook(f'b{i}_ff1')))
            self.h.append(blk.mlp.register_forward_hook(self._hook(f'b{i}_ffn')))
            self.h.append(blk.ln1.register_forward_hook(self._hook(f'b{i}_ln1')))
            self.h.append(blk.ln2.register_forward_hook(self._hook(f'b{i}_ln2')))
        self.h.append(m.ln_f.register_forward_hook(self._hook('ln_f')))

    def remove(self):
        for h in self.h: h.remove()
        self.h.clear()

    def export(self, n_head, head_dim):
        out = {}
        # attention maps per block
        for i in range(len(self.m.blocks)):
            if f'b{i}_attn' in self.d:
                out[f'block_{i}'] = self.d[f'b{i}_attn'][0].tolist()  # (nhead,T,T)
            # Q,K,V last-token sample
            for mat in ('q', 'k', 'v'):
                key = f'b{i}_{mat}'
                if key in self.d:
                    t = self.d[key][0]  # (T, C)
                    out[f'{key}_last16'] = t[-1, :16].tolist()
            # FFN neuron activity for last token (top 32 by abs val)
            if f'b{i}_ff1' in self.d:
                ff = self.d[f'b{i}_ff1'][0, -1]  # (4*C,)
                top_vals, top_ids = ff.abs().topk(min(32, len(ff)))
                out[f'b{i}_ffn_act'] = {
                    'top_vals': top_vals.tolist(),
                    'top_ids':  top_ids.tolist(),
                    'norm':     float(ff.norm()),
                    'mean':     float(ff.mean()),
                }
        # Embedding sample
        if 'tok_emb' in self.d:
            te = self.d['tok_emb'][0, -1]
            out['tok_emb_last16'] = te[:16].tolist()
            out['tok_emb_norm']   = float(te.norm())
        return out

# ── API Endpoints ──────────────────────────────────────────────────────────────
@app.route('/api/model_info')
def model_info():
    total = sum(p.numel() for p in model.parameters())
    ckpt  = str(Path('checkpoints/ckpt.pt').resolve())
    vram  = 0
    if torch.cuda.is_available():
        vram = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    # Training log quick scan
    train_log = {}
    logf = Path('logs/training.log')
    if logf.exists():
        lines = logf.read_text(errors='ignore').splitlines()
        for ln in reversed(lines[-200:]):
            if 'train_loss' in ln or 'val_loss' in ln:
                train_log['last_line'] = ln.strip(); break
    return jsonify({
        'params': total, 'n_layer': config.n_layer, 'n_head': config.n_head,
        'n_embd': config.n_embd, 'context_length': config.context_length,
        'vocab_size': config.vocab_size, 'device': device,
        'vram_gb': vram, 'ckpt_step': _ckpt_step, 'best_val': _best_val,
        'checkpoint': ckpt, 'train_log': train_log,
    })

@app.route('/api/system')
def system_metrics():
    out = {'gpu_mem_used': 0, 'gpu_mem_total': 0, 'gpu_util': 0,
           'cpu': 0, 'ram_used': 0, 'ram_total': 0}
    if torch.cuda.is_available():
        out['gpu_mem_used']  = round(torch.cuda.memory_allocated() / 1e6, 1)
        out['gpu_mem_total'] = round(torch.cuda.get_device_properties(0).total_memory / 1e6, 1)
    if HAS_PSUTIL:
        out['cpu']       = psutil.cpu_percent()
        vm               = psutil.virtual_memory()
        out['ram_used']  = round(vm.used / 1e9, 2)
        out['ram_total'] = round(vm.total / 1e9, 2)
    return jsonify(out)

@app.route('/api/analyze', methods=['POST'])
def analyze():
    global _gen_count
    data   = request.get_json() or {}
    prompt = data.get('prompt', '')
    temp   = float(data.get('temperature', 0.75))
    top_k  = data.get('top_k', 40)
    if top_k: top_k = int(top_k)
    if not prompt:
        return jsonify({'error': 'empty'}), 400

    prompt = prompt[-config.context_length:]
    tokens = tokenizer.encode(prompt)
    chars  = list(prompt)
    idx    = torch.tensor([tokens], dtype=torch.long, device=device)

    tracker = DeepTracker(model)
    tracker.register()
    t0 = time.time()
    model.eval()
    with torch.no_grad():
        logits, _ = model(idx)
        next_logits = logits[0, -1, :] / max(temp, 1e-8)
        if top_k:
            v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits[next_logits < v[-1]] = float('-inf')
        probs = F.softmax(next_logits, dim=-1).cpu().numpy()
    elapsed = time.time() - t0
    tracker.remove()

    top_ids   = probs.argsort()[::-1][:20]
    preds     = [{'char': tokenizer.itos[int(i)], 'prob': float(probs[i])}
                 for i in top_ids if probs[i] > 0.0005]

    # Entropy / confidence
    import math
    entropy = -sum(float(p) * math.log(float(p) + 1e-10) for p in probs if p > 1e-10)
    confidence = float(probs[top_ids[0]]) if len(top_ids) else 0.0

    tensors = tracker.export(config.n_head, config.n_embd // config.n_head)
    _gen_count += 1

    return jsonify({
        'chars': chars, 'tokens': tokens,
        'predictions': preds,
        'tensors': tensors,
        'elapsed_ms': round(elapsed * 1000, 2),
        'entropy': round(entropy, 4),
        'confidence': round(confidence, 4),
        'token_count': len(tokens),
    })

@app.route('/api/weights/<int:layer>')
def get_weights(layer):
    """Return weight stats for a given layer."""
    if layer >= config.n_layer: return jsonify({'error': 'bad layer'}), 400
    blk = model.blocks[layer]
    out = {}
    for name, p in [('q_proj', blk.attn.q_proj.weight),
                    ('k_proj', blk.attn.k_proj.weight),
                    ('v_proj', blk.attn.v_proj.weight),
                    ('out_proj', blk.attn.out_proj.weight),
                    ('fc1', blk.mlp.fc1.weight),
                    ('fc2', blk.mlp.fc2.weight)]:
        w = p.detach().cpu().float()
        out[name] = {
            'shape': list(w.shape),
            'mean':  round(float(w.mean()), 6),
            'std':   round(float(w.std()), 6),
            'min':   round(float(w.min()), 6),
            'max':   round(float(w.max()), 6),
            'hist':  [round(float(x), 4) for x in
                      w.flatten().histc(bins=20, min=float(w.min()), max=float(w.max()))],
        }
    return jsonify(out)

# ── HTML Template ──────────────────────────────────────────────────────────────
HTML = open(Path(__file__).parent / 'explorer.html').read() \
       if (Path(__file__).parent / 'explorer.html').exists() else '<!-- no html -->'

@app.route('/')
def index():
    return render_template_string(HTML)

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    global model, tokenizer, config, device, _ckpt_step, _best_val
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='checkpoints/ckpt.pt')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f'No checkpoint at {ckpt_path}'); sys.exit(1)

    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print(f'Loading checkpoint onto {device}...')
    ckpt        = load_checkpoint(str(ckpt_path), device=device)
    config      = GPTConfig(**ckpt['config'])
    config.device = device
    _ckpt_step  = ckpt.get('step', 0)
    _best_val   = ckpt.get('best_val_loss', 0.0)

    tokenizer = CharTokenizer.from_vocab(ckpt['stoi'], ckpt['itos'])
    model     = GPT(config).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    print(f'\n⚡ MiniGPT Transformer Explorer')
    print(f'   Open: http://localhost:{args.port}')
    print('=' * 50)
    app.run(host='0.0.0.0', port=args.port, debug=False)

if __name__ == '__main__':
    main()
