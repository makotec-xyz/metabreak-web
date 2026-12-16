// Pure-JS INT8 forward pass for Splendor G10 (EntityAttentionSplendorPolicy, 1.15M params).
// Zero external dependencies. Works in browser and Node.js.

(function (root) {
  'use strict';

  const TAKE_MATRIX = (() => {
    const mat = new Float32Array(30 * 5);
    const triples = [
      [0, 1, 2], [0, 1, 3], [0, 1, 4], [0, 2, 3], [0, 2, 4],
      [0, 3, 4], [1, 2, 3], [1, 2, 4], [1, 3, 4], [2, 3, 4]
    ];
    const pairs = [
      [0, 1], [0, 2], [0, 3], [0, 4], [1, 2],
      [1, 3], [1, 4], [2, 3], [2, 4], [3, 4]
    ];
    for (let i = 0; i < 10; i++) {
      mat[i * 5 + triples[i][0]] = 1;
      mat[i * 5 + triples[i][1]] = 1;
      mat[i * 5 + triples[i][2]] = 1;
    }
    for (let i = 0; i < 10; i++) {
      mat[(10 + i) * 5 + pairs[i][0]] = 1;
      mat[(10 + i) * 5 + pairs[i][1]] = 1;
    }
    for (let c = 0; c < 5; c++) {
      mat[(20 + c) * 5 + c] = 1;
      mat[(25 + c) * 5 + c] = 2;
    }
    return mat;
  })();

  // Exact erf approximation (Abramowitz & Stegun 7.1.26, max error 1.5e-7)
  function erf(x) {
    const sign = x < 0 ? -1 : 1;
    const ax = Math.abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const y =
      1.0 -
      (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
        t) *
        Math.exp(-ax * ax);
    return sign * y;
  }

  const INV_SQRT2 = Math.SQRT1_2;
  function geluInPlace(arr) {
    for (let i = 0; i < arr.length; i++) {
      const x = arr[i];
      arr[i] = 0.5 * x * (1.0 + erf(x * INV_SQRT2));
    }
    return arr;
  }

  function layerNormRows(x, rows, dim, w, b) {
    const out = new Float32Array(rows * dim);
    for (let r = 0; r < rows; r++) {
      const off = r * dim;
      let mean = 0;
      for (let i = 0; i < dim; i++) mean += x[off + i];
      mean /= dim;
      let varSum = 0;
      for (let i = 0; i < dim; i++) {
        const d = x[off + i] - mean;
        varSum += d * d;
      }
      const invStd = 1.0 / Math.sqrt(varSum / dim + 1e-5);
      for (let i = 0; i < dim; i++) {
        out[off + i] = (x[off + i] - mean) * invStd * w[i] + b[i];
      }
    }
    return out;
  }

  function linearRows(x, rows, inDim, weightObj, bias) {
    const outDim = weightObj.shape[0];
    const q = weightObj.q;
    const s = weightObj.s;
    const out = new Float32Array(rows * outDim);
    for (let r = 0; r < rows; r++) {
      const xOff = r * inDim;
      const yOff = r * outDim;
      for (let o = 0; o < outDim; o++) {
        const wOff = o * inDim;
        let acc = 0;
        for (let i = 0; i < inDim; i++) {
          acc += x[xOff + i] * q[wOff + i];
        }
        out[yOff + o] = acc * s[o] + (bias ? bias[o] : 0);
      }
    }
    return out;
  }

  function parseWeights(arrayBuffer) {
    const dv = new DataView(arrayBuffer);
    const headerLen = dv.getUint32(0, true);
    const headerBytes = new Uint8Array(arrayBuffer, 4, headerLen);
    const headerStr = new TextDecoder('utf-8').decode(headerBytes).replace(/\0+$/, '');
    const meta = JSON.parse(headerStr);
    const dataStart = 4 + headerLen;
    const tensors = {};

    for (const [k, info] of Object.entries(meta.tensors)) {
      if (info.dtype === 'qint8_row') {
        const q = new Int8Array(arrayBuffer, dataStart + info.q_offset, info.q_bytes);
        const s = new Float32Array(arrayBuffer, dataStart + info.s_offset, info.s_bytes / 4);
        tensors[k] = { dtype: 'qint8_row', shape: info.shape, q, s };
      } else {
        const f32 = new Float32Array(arrayBuffer, dataStart + info.offset, info.bytes / 4);
        tensors[k] = f32;
      }
    }
    return tensors;
  }

  class SplendorG10Model {
    constructor(arrayBuffer) {
      this.t = parseWeights(arrayBuffer);
    }

    forward(obs) {
      const t = this.t;
      const bank = obs.subarray(0, 6);
      const boardCards = obs.subarray(6, 150);   // 12 x 12
      const nobles = obs.subarray(150, 168);     // 3 x 6
      const selfCore = obs.subarray(168, 181);   // 13
      const selfRes = obs.subarray(181, 217);    // 3 x 12
      const oppCore = obs.subarray(217, 231);    // 14
      const oppResFlat = obs.subarray(231, 249); // 18
      const meta = obs.subarray(249, 261);       // 12
      const legalMask = obs.subarray(261, 337);  // 76

      // 15 cards (12 board + 3 reserved)
      const cards = new Float32Array(15 * 12);
      cards.set(boardCards, 0);
      cards.set(selfRes, 144);

      const present = new Float32Array(15);
      const selfGems = [selfCore[0] * 4, selfCore[1] * 4, selfCore[2] * 4, selfCore[3] * 4, selfCore[4] * 4];
      const selfGold = selfCore[5] * 5;
      const selfBon = [selfCore[6] * 7, selfCore[7] * 7, selfCore[8] * 7, selfCore[9] * 7, selfCore[10] * 7];
      const oppGems = [oppCore[0] * 4, oppCore[1] * 4, oppCore[2] * 4, oppCore[3] * 4, oppCore[4] * 4];
      const oppGold = oppCore[5] * 5;
      const oppBon = [oppCore[6] * 7, oppCore[7] * 7, oppCore[8] * 7, oppCore[9] * 7, oppCore[10] * 7];

      // Noble features (3 x 11) + noble_need_by_color (5)
      const nobleIn = new Float32Array(3 * 11);
      const nPresent = new Float32Array(3);
      const nobleNeed = new Float32Array(5);
      for (let n = 0; n < 3; n++) {
        const nOff = n * 6;
        const np = nobles[nOff];
        nPresent[n] = np;
        const oOff = n * 11;
        for (let k = 0; k < 6; k++) nobleIn[oOff + k] = nobles[nOff + k];
        for (let c = 0; c < 5; c++) {
          const ns = Math.max(0, nobles[nOff + 1 + c] * 4.0 - selfBon[c]) / 4.0;
          nobleIn[oOff + 6 + c] = ns;
          nobleNeed[c] += ns * np;
        }
      }

      // Build 15 x 31 card_in + color_demand (5)
      const cardIn = new Float32Array(15 * 31);
      const colorDemandSum = new Float32Array(5);
      let nearCount = 0;

      for (let i = 0; i < 15; i++) {
        const cOff = i * 12;
        const p = cards[cOff];
        present[i] = p;
        const oOff = i * 31;
        for (let k = 0; k < 12; k++) cardIn[oOff + k] = cards[cOff + k];

        let shortSum = 0;
        let oppShortSum = 0;
        const shortArr = [0, 0, 0, 0, 0];
        for (let c = 0; c < 5; c++) {
          const cost = Math.fround(cards[cOff + 7 + c] * 7.0);
          const net = Math.fround(Math.max(0, cost - selfBon[c]));
          const sh = Math.fround(Math.max(0, net - selfGems[c]));
          shortArr[c] = sh;
          shortSum = Math.fround(shortSum + sh);
          cardIn[oOff + 12 + c] = Math.fround(net / 7.0);
          cardIn[oOff + 17 + c] = Math.fround(sh / 7.0);

          const oNet = Math.fround(Math.max(0, cost - oppBon[c]));
          oppShortSum = Math.fround(oppShortSum + Math.fround(Math.max(0, oNet - oppGems[c])));
        }
        const goldDef = Math.fround(Math.max(0, shortSum - selfGold));
        const isAff = (goldDef <= 1e-4 ? 1.0 : 0.0) * p;
        const isBoard = i < 12 ? 1.0 : 0.0;
        const oppDef = Math.fround(Math.max(0, oppShortSum - oppGold)) * isBoard;
        const oppAff = (oppDef <= 1e-4 ? 1.0 : 0.0) * p * isBoard;

        let syn = 0;
        for (let c = 0; c < 5; c++) syn += cards[cOff + 1 + c] * nobleNeed[c];
        syn *= p;

        cardIn[oOff + 22] = Math.fround(goldDef / 7.0);
        cardIn[oOff + 23] = isAff;
        cardIn[oOff + 24] = Math.fround(oppDef / 7.0);
        cardIn[oOff + 25] = oppAff;
        cardIn[oOff + 26] = syn;
        const slotIdx = i < 12 ? Math.floor(i / 4) : 3;
        cardIn[oOff + 27 + slotIdx] = 1.0;

        const near = (goldDef <= 4.0 + 1e-6 ? 1.0 : 0.0) * p;
        nearCount += near;
        for (let c = 0; c < 5; c++) colorDemandSum[c] += shortArr[c] * near;
      }

      const colorDemand = new Float32Array(5);
      const nearDenom = Math.max(1.0, nearCount) * 4.0;
      for (let c = 0; c < 5; c++) colorDemand[c] = colorDemandSum[c] / nearDenom;

      // card_encoder (2-layer Linear -> LN -> GELU)
      let cardEmb = linearRows(cardIn, 15, 31, t['card_encoder.0.weight'], t['card_encoder.0.bias']);
      cardEmb = layerNormRows(cardEmb, 15, 96, t['card_encoder.1.weight'], t['card_encoder.1.bias']);
      geluInPlace(cardEmb);
      cardEmb = linearRows(cardEmb, 15, 96, t['card_encoder.3.weight'], t['card_encoder.3.bias']);
      cardEmb = layerNormRows(cardEmb, 15, 96, t['card_encoder.4.weight'], t['card_encoder.4.bias']);
      geluInPlace(cardEmb);
      for (let i = 0; i < 15; i++) {
        const p = present[i];
        if (p < 0.5) cardEmb.fill(0, i * 96, (i + 1) * 96);
      }

      // 2x CardSelfAttentionBlock (4 heads, head_dim = 24)
      for (let b = 0; b < 2; b++) {
        const pfx = `card_attn_blocks.${b}`;
        const h = layerNormRows(cardEmb, 15, 96, t[`${pfx}.ln1.weight`], t[`${pfx}.ln1.bias`]);
        const qkv = linearRows(h, 15, 96, t[`${pfx}.qkv.weight`], t[`${pfx}.qkv.bias`]); // 15 x 288
        const ctx = new Float32Array(15 * 96);
        const scale = 1.0 / Math.sqrt(24);
        const scores = new Float32Array(15);

        for (let hd = 0; hd < 4; hd++) {
          const hOff = hd * 24;
          for (let qi = 0; qi < 15; qi++) {
            const qBase = qi * 288 + hOff;
            let maxS = -1e30;
            for (let ki = 0; ki < 15; ki++) {
              if (present[ki] < 0.5) {
                scores[ki] = -1e9;
              } else {
                const kBase = ki * 288 + 96 + hOff;
                let dot = 0;
                for (let d = 0; d < 24; d++) dot += qkv[qBase + d] * qkv[kBase + d];
                scores[ki] = dot * scale;
              }
              if (scores[ki] > maxS) maxS = scores[ki];
            }
            let sumExp = 0;
            for (let ki = 0; ki < 15; ki++) {
              scores[ki] = Math.exp(scores[ki] - maxS);
              sumExp += scores[ki];
            }
            const cBase = qi * 96 + hOff;
            for (let ki = 0; ki < 15; ki++) {
              const aw = scores[ki] / sumExp;
              const vBase = ki * 288 + 192 + hOff;
              for (let d = 0; d < 24; d++) ctx[cBase + d] += aw * qkv[vBase + d];
            }
          }
        }

        const proj = linearRows(ctx, 15, 96, t[`${pfx}.proj.weight`], t[`${pfx}.proj.bias`]);
        for (let i = 0; i < 15; i++) {
          const p = present[i];
          const off = i * 96;
          for (let d = 0; d < 96; d++) cardEmb[off + d] = (cardEmb[off + d] + proj[off + d]) * p;
        }

        const h2 = layerNormRows(cardEmb, 15, 96, t[`${pfx}.ln2.weight`], t[`${pfx}.ln2.bias`]);
        let ff = linearRows(h2, 15, 96, t[`${pfx}.ffn.0.weight`], t[`${pfx}.ffn.0.bias`]);
        geluInPlace(ff);
        ff = linearRows(ff, 15, 192, t[`${pfx}.ffn.2.weight`], t[`${pfx}.ffn.2.bias`]);
        for (let i = 0; i < 15; i++) {
          const p = present[i];
          const off = i * 96;
          for (let d = 0; d < 96; d++) cardEmb[off + d] = (cardEmb[off + d] + ff[off + d]) * p;
        }
      }

      // Card pooling (mean, max, attn_pool)
      let pCnt = 0;
      for (let i = 0; i < 15; i++) pCnt += present[i];
      const pDenom = Math.max(1.0, pCnt);
      const cardMean = new Float32Array(96);
      const cardMax = new Float32Array(96);
      cardMax.fill(pCnt > 0.5 ? -1e4 : 0);

      for (let i = 0; i < 15; i++) {
        const off = i * 96;
        for (let d = 0; d < 96; d++) {
          cardMean[d] += cardEmb[off + d] / pDenom;
          if (present[i] >= 0.5 && cardEmb[off + d] > cardMax[d]) cardMax[d] = cardEmb[off + d];
        }
      }

      const poolLogits = linearRows(cardEmb, 15, 96, t['card_pool_attn.weight'], t['card_pool_attn.bias']);
      let maxPl = -1e30;
      for (let i = 0; i < 15; i++) {
        if (present[i] < 0.5) poolLogits[i] = -1e9;
        if (poolLogits[i] > maxPl) maxPl = poolLogits[i];
      }
      let sumPl = 0;
      for (let i = 0; i < 15; i++) {
        poolLogits[i] = Math.exp(poolLogits[i] - maxPl);
        sumPl += poolLogits[i];
      }
      const cardAttnPool = new Float32Array(96);
      for (let i = 0; i < 15; i++) {
        const w = poolLogits[i] / sumPl;
        const off = i * 96;
        for (let d = 0; d < 96; d++) cardAttnPool[d] += cardEmb[off + d] * w;
      }

      // Noble encoder (3 x 11 -> 3 x 48)
      let nobleEmb = linearRows(nobleIn, 3, 11, t['noble_encoder.0.weight'], t['noble_encoder.0.bias']);
      nobleEmb = layerNormRows(nobleEmb, 3, 48, t['noble_encoder.1.weight'], t['noble_encoder.1.bias']);
      geluInPlace(nobleEmb);
      let nCnt = 0;
      for (let n = 0; n < 3; n++) {
        nCnt += nPresent[n];
        if (nPresent[n] < 0.5) nobleEmb.fill(0, n * 48, (n + 1) * 48);
      }
      const nDenom = Math.max(1.0, nCnt);
      const nobleMean = new Float32Array(48);
      const nobleMax = new Float32Array(48);
      nobleMax.fill(nCnt > 0.5 ? -1e4 : 0);
      for (let n = 0; n < 3; n++) {
        const off = n * 48;
        for (let d = 0; d < 48; d++) {
          nobleMean[d] += nobleEmb[off + d] / nDenom;
          if (nPresent[n] >= 0.5 && nobleEmb[off + d] > nobleMax[d]) nobleMax[d] = nobleEmb[off + d];
        }
      }

      // Global input (528)
      const globalIn = new Float32Array(528);
      let gOff = 0;
      for (const part of [bank, selfCore, oppCore, oppResFlat, meta, legalMask, colorDemand, cardMean, cardMax, cardAttnPool, nobleMean, nobleMax]) {
        globalIn.set(part, gOff);
        gOff += part.length;
      }

      // Global trunk
      let g = linearRows(globalIn, 1, 528, t['global_in_proj.0.weight'], t['global_in_proj.0.bias']);
      g = layerNormRows(g, 1, 384, t['global_in_proj.1.weight'], t['global_in_proj.1.bias']);
      geluInPlace(g);

      for (let b = 0; b < 2; b++) {
        const pfx = `global_blocks.${b}`;
        const h = layerNormRows(g, 1, 384, t[`${pfx}.ln.weight`], t[`${pfx}.ln.bias`]);
        let r = linearRows(h, 1, 384, t[`${pfx}.net.0.weight`], t[`${pfx}.net.0.bias`]);
        geluInPlace(r);
        r = linearRows(r, 1, 384, t[`${pfx}.net.2.weight`], t[`${pfx}.net.2.bias`]);
        for (let i = 0; i < 384; i++) g[i] += r[i];
      }
      g = layerNormRows(g, 1, 384, t['global_out_ln.weight'], t['global_out_ln.bias']);

      // Policy heads
      const gemUtil = linearRows(g, 1, 384, t['gem_util_head.weight'], t['gem_util_head.bias']); // 5
      const takeBase = linearRows(g, 1, 384, t['take_head.weight'], t['take_head.bias']); // 30
      const tailBase = linearRows(g, 1, 384, t['tail_head.weight'], t['tail_head.bias']); // 10

      const logits = new Float32Array(76);
      for (let i = 0; i < 30; i++) {
        let dot = 0;
        for (let c = 0; c < 5; c++) dot += gemUtil[c] * TAKE_MATRIX[i * 5 + c];
        logits[i] = dot + takeBase[i];
      }

      const gBuy = linearRows(g, 1, 384, t['g_to_buy.weight'], t['g_to_buy.bias']); // 96
      const buyCtx = new Float32Array(15 * 96);
      for (let i = 0; i < 15; i++) {
        for (let d = 0; d < 96; d++) buyCtx[i * 96 + d] = cardEmb[i * 96 + d] + gBuy[d];
      }
      geluInPlace(buyCtx);
      const buyLogits = linearRows(buyCtx, 15, 96, t['buy_card_head.weight'], t['buy_card_head.bias']);
      logits.set(buyLogits, 30);

      const gRes = linearRows(g, 1, 384, t['g_to_res.weight'], t['g_to_res.bias']); // 96
      const resCtx = new Float32Array(12 * 96);
      for (let i = 0; i < 12; i++) {
        for (let d = 0; d < 96; d++) resCtx[i * 96 + d] = cardEmb[i * 96 + d] + gRes[d];
      }
      geluInPlace(resCtx);
      const resLogits = linearRows(resCtx, 12, 96, t['res_card_head.weight'], t['res_card_head.bias']);
      logits.set(resLogits, 45);

      for (let i = 0; i < 10; i++) {
        logits[57 + i] = tailBase[i] + (i >= 3 && i < 8 ? -gemUtil[i - 3] : 0);
      }

      const gNoble = linearRows(g, 1, 384, t['g_to_noble.weight'], t['g_to_noble.bias']); // 48
      const nobleCtx = new Float32Array(3 * 48);
      for (let n = 0; n < 3; n++) {
        for (let d = 0; d < 48; d++) nobleCtx[n * 48 + d] = nobleEmb[n * 48 + d] + gNoble[d];
      }
      geluInPlace(nobleCtx);
      const nobleLogits = linearRows(nobleCtx, 3, 48, t['noble_pick_head.weight'], t['noble_pick_head.bias']);
      logits.set(nobleLogits, 67);

      const payGoldSub = linearRows(g, 1, 384, t['pay_gold_sub_head.weight'], t['pay_gold_sub_head.bias']);
      for (let c = 0; c < 5; c++) logits[70 + c] = payGoldSub[c] + gemUtil[c];
      const payGoldConfirm = linearRows(g, 1, 384, t['pay_gold_confirm_head.weight'], t['pay_gold_confirm_head.bias']);
      logits[75] = payGoldConfirm[0];

      // Value head
      let vh = linearRows(g, 1, 384, t['value_head.0.weight'], t['value_head.0.bias']);
      geluInPlace(vh);
      const val = linearRows(vh, 1, 192, t['value_head.2.weight'], t['value_head.2.bias'])[0];

      // Pick best legal action
      let bestAction = 66;
      let bestLogit = -1e30;
      for (let a = 0; a < 76; a++) {
        if (legalMask[a] > 0.5 && logits[a] > bestLogit) {
          bestLogit = logits[a];
          bestAction = a;
        }
      }

      return { action: bestAction, logits, value: val };
    }
  }

  const api = { SplendorG10Model, parseWeights };
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  } else {
    root.SplendorG10AI = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
