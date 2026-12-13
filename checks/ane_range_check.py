#!/usr/bin/env python3
"""Stress-test ANE FP16 scaling factors (UP_CONV=32, UP_ATTN=16, UP_MLP=4, rms up=4) on diverse text.

Runs chunk 0 (2048 tok on GPU) + chunk 1 (2048 tok on SplitReader ANE & GPU reference) on:
  1. code        (Metal + Python source)
  2. numbers     (dense JSON, scientific tables, long numeric sequences)
  3. non_english (Turkish, Japanese, Chinese, Arabic, Cyrillic, German, Math/Emoji)

Reports:
  - Peak |val| at every scaled stage vs FP16 value ceiling (65,504) and FP16 squaring ceiling (255.9 = sqrt(65504))
  - Actual SplitReader ANE vs GPU KL, top-1 match, and finite/NaN check across all 6 segments.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import mlx.core as mx
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.ne.segment import UP_ATTN, UP_CONV, UP_MLP
from engine.ne.split import SplitReader, T
from engine.prompt import read_chunk
from engine.runtime import make_hybrid_cache, patch_model
from engine.weights import load


def build_stress_prompts(tok, length: int = 4096) -> dict[str, list[int]]:
    code_txt = (
        (ROOT / "engine/kernels_attn.py").read_text(errors="ignore")
        + "\n"
        + (ROOT / "co-lead-notes/ref/modeling_lfm3.py").read_text(errors="ignore")
    )

    num_lines = []
    for i in range(600):
        num_lines.append(
            f'{{"id":{i:06d},"ts":{1765500000+i*17},"val":{i*1.23456789e-3:.9f},'
            f'"big":{999999999999 - i*137},"hex":"0x{i*0xdead:08x}","arr":[{i},{i*2},{i*3},{i*i}]}}'
        )
    num_txt = "[\n" + ",\n".join(num_lines) + "\n]\n"

    non_en_block = (
        "Türkçe teknik özet: Büyük dil modellerinde uzun bağlam penceresi (262.144 jeton) için bellek bant genişliği en kritik darboğazdır. "
        "日本語の解説：Apple Siliconの統合メモリ環境では、注意機構のKVキャッシュを8ビット量子化することで帯域幅の消費を半減できます。"
        "中文技术说明：混合架构结合了短卷积层、滑动窗口注意力和全局分组查询注意力，在保持质量的同时显著降低计算量。"
        "ملخص تقني بالعربية: تشغيل النماذج اللغوية الضخمة بسياق طويل يتطلب موازنة دقيقة بين المعالج الرسومي والمحرك العصبي. "
        "Русский текст: Квантование кэша ключей и значений до 8 бит практически не влияет на распределение логитов модели. "
        "Deutsch: Präzisionsgrenzen von FP16 (65504) erfordern sorgfältige Skalierung vor RMSNorm-Quadrierung. "
        "Math & symbols: ∑_{i=1}^{262144} α_i · exp(q_i^T k_j / √128) ≤ ∞; ∀ε>0 ∃δ>0; 🚀🔥⚡🧪📊\n"
    )
    non_en_txt = non_en_block * 40

    out = {}
    for name, txt in [("code", code_txt), ("numbers", num_txt), ("non_english", non_en_txt)]:
        ids = tok.encode(txt, add_special_tokens=False)
        while len(ids) < length:
            ids = ids + ids
        out[name] = ids[:length]
    return out


def measure_scaled_peaks(lm, chunk0: mx.array, chunk1: mx.array) -> dict:
    """Measure exact peak |value| at EVERY scaled step in segment.py on chunk1 (all 24 layers)."""
    c = make_hybrid_cache(lm, 4096 + 64)
    _ = lm.model(chunk0, c)
    mx.eval([x.state for x in c])

    peaks = {
        "rms_in_x4_max": 0.0,       # |4 * x| before squaring (FP16 sq ceiling = 255.9)
        "conv_bx_x32_max": 0.0,     # |b * 32 * v| (FP16 val ceiling = 65504)
        "conv_out_x32_max": 0.0,    # |out_proj(y_conv * 32)| before rms squaring (FP16 sq ceiling = 255.9!)
        "attn_o_x16_max": 0.0,      # |gated_o * 16| (FP16 val ceiling = 65504)
        "attn_proj_x16_max": 0.0,   # |o_proj(gated_o * 16)| before rms squaring (FP16 sq ceiling = 255.9!)
        "mlp_h_x4_max": 0.0,        # |silu(w1)*w3 * 4| (FP16 val ceiling = 65504)
        "mlp_w2_x4_max": 0.0,       # |w2(h * 4)| before rms squaring (FP16 sq ceiling = 255.9!)
    }
    worst_layer = {}

    def upd(k: str, arr: mx.array, lid: int) -> None:
        v = float(mx.max(mx.abs(arr.astype(mx.float32))).item())
        if v > peaks[k]:
            peaks[k] = round(v, 3)
            worst_layer[k] = lid

    L = int(chunk1.shape[1])
    h = lm.model.embed_tokens(chunk1)
    for lid, (layer, lc) in enumerate(zip(lm.model.layers, c)):
        upd("rms_in_x4_max", h * 4.0, lid)
        z = layer.operator_norm(h)
        if layer.layer_type == "conv":
            BCx = layer.conv.in_proj(z)
            B, C, x_c = mx.split(BCx, 3, axis=-1)
            Bx = B * x_c
            upd("conv_bx_x32_max", Bx * UP_CONV, lid)
            st = lc[0]
            Bx_cat = mx.concatenate([st, Bx], axis=1)
            lc[0] = Bx_cat[:, -6:, :]
            lc.advance(L)
            y = C * layer.conv.conv(Bx_cat)
            out_lin = layer.conv.out_proj(y)
            upd("conv_out_x32_max", out_lin * UP_CONV, lid)
            h = h + layer.post_operator_norm(out_lin)
        else:
            a = layer.self_attn
            q = a.q_norm(a.q_proj(z).reshape(1, L, a.n_heads, a.head_dim)).transpose(0, 2, 1, 3)
            k = a.k_norm(a.k_proj(z).reshape(1, L, a.n_kv_heads, a.head_dim)).transpose(0, 2, 1, 3)
            v = a.v_proj(z).reshape(1, L, a.n_kv_heads, a.head_dim).transpose(0, 2, 1, 3)
            off = lc.offset
            q = a.rope(q, off)
            k = a.rope(k, off)
            if layer.layer_type == "full_attention":
                lc.append(k, v)
                o = lc.attend(q, scale=a.scale)
            else:
                mask = lc.make_mask(L, return_array=False, window_size=256)
                kf, vf = lc.update_and_fetch(k, v)
                o = mx.fast.scaled_dot_product_attention(q, kf, vf, scale=a.scale, mask=mask)
            o = o.transpose(0, 2, 1, 3) * mx.sigmoid(a.gate_proj(z))[..., None]
            o_flat = o.reshape(1, L, -1)
            upd("attn_o_x16_max", o_flat * UP_ATTN, lid)
            o_lin = a.o_proj(o_flat)
            upd("attn_proj_x16_max", o_lin * UP_ATTN, lid)
            h = h + layer.post_operator_norm(o_lin)

        upd("rms_in_x4_max", h * 4.0, lid)
        zf = layer.ffn_norm(h)
        m = layer.feed_forward
        # silu(w1) * w3
        w1z = m.w1(zf)
        mh = (w1z * mx.sigmoid(w1z)) * m.w3(zf)
        upd("mlp_h_x4_max", mh * UP_MLP, lid)
        mw2 = m.w2(mh)
        upd("mlp_w2_x4_max", mw2 * UP_MLP, lid)
        h = h + layer.post_ffn_norm(mw2)
        mx.eval(h)

    del c
    mx.clear_cache()
    return {"peaks": peaks, "worst_layer": worst_layer}


def main() -> None:
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), trust_remote_code=True)
    lm = patch_model(load(dtype=mx.float16))
    sr = SplitReader(lm)
    prompts = build_stress_prompts(tok, length=2 * T)

    f32 = lambda a: a.astype(mx.float32)
    logits = lambda h: f32(lm.model.embed_tokens.as_linear(h))[0, 0]

    report = {"ceilings": {"fp16_val": 65504.0, "fp16_sq_sqrt": 255.94}, "prompts": {}}
    for name, ids in prompts.items():
        c0 = mx.array(ids[:T], dtype=mx.int32)[None]
        c1 = mx.array(ids[T : 2 * T], dtype=mx.int32)[None]

        # 1. Exact peak activation audit across all 24 layers
        audit = measure_scaled_peaks(lm, c0, c1)

        # 2. Real SplitReader ANE vs GPU read_chunk comparison on chunk 1
        ca = make_hybrid_cache(lm, 2 * T + 64)
        _ = read_chunk(lm, c0, ca); mx.eval([x.state for x in ca])
        ha = read_chunk(lm, c1, ca); mx.eval(ha, [x.state for x in ca])

        cb = make_hybrid_cache(lm, 2 * T + 64)
        _ = read_chunk(lm, c0, cb); mx.eval([x.state for x in cb])
        sr.load_state(cb)
        hb = sr.read_chunk(c1, cb); sr.store_state(cb, 2 * T); mx.eval(hb, [x.state for x in cb])

        la, lb = logits(ha), logits(hb)
        finite = bool(mx.all(mx.isfinite(lb)).item()) and all(np.all(np.isfinite(v)) for v in sr.state.values())
        max_state = max(float(np.max(np.abs(v))) for v in sr.state.values())
        if finite:
            p, q = mx.log(mx.softmax(la)), mx.log(mx.softmax(lb))
            kl = float((mx.exp(p) * (p - q)).sum().item())
            max_ld = float(mx.max(mx.abs(la - lb)).item())
            same_top1 = int(la.argmax().item()) == int(lb.argmax().item())
        else:
            kl, max_ld, same_top1 = float("nan"), float("nan"), False

        row = {
            **audit,
            "ane_finite": finite,
            "ane_max_state_abs": round(max_state, 3),
            "ane_vs_gpu_kl": kl,
            "ane_vs_gpu_max_logit_diff": round(max_ld, 4) if finite else None,
            "same_top1": same_top1,
        }
        report["prompts"][name] = row
        pks = audit["peaks"]
        wl = audit["worst_layer"]
        print(
            f"[{name:11s}] finite={finite} top1={same_top1} KL={kl:.2e} max_ld={max_ld:.4f} | "
            f"rms*4={pks['rms_in_x4_max']:.1f}(L{wl['rms_in_x4_max']}) "
            f"conv_out*32={pks['conv_out_x32_max']:.1f}(L{wl['conv_out_x32_max']}) "
            f"attn_o_proj*16={pks['attn_proj_x16_max']:.1f}(L{wl['attn_proj_x16_max']}) "
            f"mlp_w2*4={pks['mlp_w2_x4_max']:.1f}(L{wl['mlp_w2_x4_max']}) "
            f"bx*32={pks['conv_bx_x32_max']:.1f} state_max={max_state:.1f}",
            flush=True,
        )
        del ca, cb
        mx.clear_cache()

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_p = ROOT / "co-lead-notes/ane-fp16-range.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"DONE in {report['elapsed_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
