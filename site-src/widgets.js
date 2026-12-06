// Bespoke Interactive Labs for The Smol Training Playbook (CN Guide)
(function () {
  const REGISTRY = {
    'smol-roadmap'(el) {
      const TRACKS = [
        { k: 'all', t: '全部 10 章' },
        { k: 'arch', t: '消融、架构与数据 (P1–P4)' },
        { k: 'train', t: '预训练与后训练 (P5–P7)' },
        { k: 'infra', t: 'GPU 与集群基建 (P8–P10)' }
      ];
      const MODS = [
        { tr: 'arch', u: 'small-ablations/', n: 'Part 1 · 小规模消融实验', d: '30B 消融基线、框架选型与严格实验纪律' },
        { tr: 'arch', u: 'architecture-design/', n: 'Part 2 · 架构设计 I', d: 'GQA/MLA、RoPE/NoPE 混合位置编码与 Document Masking' },
        { tr: 'arch', u: 'architecture-tok-opt/', n: 'Part 3 · 架构设计 II', d: 'Tokenizer、Tied Embeddings、WSD 调度与 Scaling Laws' },
        { tr: 'arch', u: 'data-curation/', n: 'Part 4 · 数据策展艺术', d: 'SmolLM3 11T 三阶段数据配比与高质量退火配方' },
        { tr: 'train', u: 'training-marathon/', n: 'Part 5 · 预训练马拉松', d: '起飞清单、Loss Spike / TP Bug 排查与 Mid-Training' },
        { tr: 'train', u: 'post-training-sft/', n: 'Part 6 · 后训练 I：SFT', d: '评测先行、/think 开关模板、Sequence Packing 与消融' },
        { tr: 'train', u: 'post-training-rl/', n: 'Part 7 · 后训练 II：APO/GRPO', d: '偏好优化（DPO/APO）与 On-Policy GRPO 推理强化学习' },
        { tr: 'infra', u: 'infra-gpu-networking/', n: 'Part 8 · 基础设施 I', d: 'GPU SM/HBM 微架构、Nsight Compute 与 EFA/NCCL 网络' },
        { tr: 'infra', u: 'infra-resilience-throughput/', n: 'Part 9 · 基础设施 II', d: 'FSx/GDS 存储、集群故障恢复与数据加载吞吐优化' },
        { tr: 'infra', u: 'conclusion-references/', n: 'Part 10 · 总结与文献', d: '全链路经验复盘与原书完整参考文献索引' }
      ];
      let cur = 'all';
      function render() {
        const list = cur === 'all' ? MODS : MODS.filter(m => m.tr === cur);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互阅读地图 · 按训练阶段筛选 SmolLM3 全栈实战手记</div>
            <div class="w-btn-group">${TRACKS.map(t => `<button type="button" class="w-btn ${t.k === cur ? 'active' : ''}" data-k="${t.k}">${t.t}</button>`).join('')}</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:0.6rem;">
            ${list.map(m => `<a href="${m.u}" style="display:block;padding:0.75rem 0.85rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);text-decoration:none;color:var(--text);"><div style="font-weight:700;font-size:0.86rem;color:var(--primary);margin-bottom:0.2rem;">${m.n} →</div><div style="font-size:0.78rem;color:var(--text-muted);line-height:1.5;">${m.d}</div></a>`).join('')}
          </div>
        `;
        el.querySelectorAll('[data-k]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.k; render(); }));
      }
      render();
    },

    'smol-wsd-calc'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互实验室 · WSD（Warmup-Stable-Decay）学习率与 11T Token 三阶段预算</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>总训练量 D (T tokens)</span><span class="w-val" data-vd>11.0 T</span></span><input type="range" min="1" max="15" step="0.5" value="11" data-d /></label>
          <label class="w-field"><span class="w-field-row"><span>Decay 退火占比 (%)</span><span class="w-val" data-vp>10%</span></span><input type="range" min="5" max="25" step="1" value="10" data-p /></label>
          <label class="w-field"><span class="w-field-row"><span>全局 Batch Size (M tokens)</span><span class="w-val" data-vb>2.36 M</span></span><input type="range" min="1" max="8" step="0.5" value="2.5" data-b /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const dEl = el.querySelector('[data-d]'), pEl = el.querySelector('[data-p]'), bEl = el.querySelector('[data-b]');
      const vd = el.querySelector('[data-vd]'), vp = el.querySelector('[data-vp]'), vb = el.querySelector('[data-vb]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const D = +dEl.value, decayPct = +pEl.value, gbs = +bEl.value;
        vd.textContent = `${D.toFixed(1)} T`; vp.textContent = `${decayPct}%`; vb.textContent = `${gbs.toFixed(1)} M`;
        const decayT = D * (decayPct / 100);
        const stableT = D - decayT;
        const totalSteps = Math.round((D * 1e12) / (gbs * 1e6));
        const overtrain = (D * 1000) / 3.0; // vs 3B model
        badge.textContent = `3B 模型过训练倍率 ${overtrain.toFixed(0)} tok/param`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">Stable 阶段 Token</div><div class="w-kpi-val">${stableT.toFixed(2)} T</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Decay 高质退火 Token</div><div class="w-kpi-val" style="color:var(--primary)">${decayT.toFixed(2)} T</div></div>
          <div class="w-kpi"><div class="w-kpi-label">总优化器步数</div><div class="w-kpi-val">${(totalSteps / 1e6).toFixed(2)} M</div></div>
          <div class="w-kpi"><div class="w-kpi-label">WSD 核心优势</div><div class="w-kpi-val" style="font-size:0.78rem;">任意步数分叉退火测试数据配比</div></div>
        `;
      }
      [dEl, pEl, bEl].forEach(i => i.addEventListener('input', draw));
      draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
