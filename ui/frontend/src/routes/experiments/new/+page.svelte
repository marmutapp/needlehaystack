<script>
  import { onMount } from 'svelte';
  import { goto } from '$app/navigation';
  import { page } from '$app/stores';

  // ── static options ──────────────────────────────────────────────────────────
  const PRESETS = [
    {
      id: 'quick',
      label: 'Quick',
      desc: 'Small sweep — 3 context lengths × 5 depths. Great for a fast sanity-check.',
    },
    {
      id: 'standard',
      label: 'Standard',
      desc: 'Balanced sweep — 8 context lengths × 10 depths. Good default for most use-cases.',
    },
    {
      id: 'full',
      label: 'Full',
      desc: 'Comprehensive sweep — 15 context lengths × 20 depths. Thorough but expensive.',
    },
  ];

  const TASK_TYPES = [
    { id: 's_rt',       label: 'Single-Needle Retrieval (s_rt)' },
    { id: 'm_rt',       label: 'Multi-Needle Retrieval (m_rt)' },
    { id: 'm_rs',       label: 'Multi-Needle Reasoning (m_rs)' },
    { id: 'atc',        label: 'Ancestral Trace Challenge (atc)' },
    { id: 'counting',   label: 'Counting' },
    { id: 'key_value',  label: 'Key-Value Lookup' },
    { id: 'conflicting',label: 'Conflicting Information' },
  ];

  const HAYSTACK_SOURCES = [
    { id: 'paul_graham', label: 'Paul Graham Essays' },
    { id: 'wikipedia',   label: 'Wikipedia Articles' },
    { id: 'synthetic',   label: 'Synthetic Text' },
  ];

  // ── state ────────────────────────────────────────────────────────────────────
  let allProviders = {};       // { providerId: { configured, models } }
  let loadingProviders = true;
  let fetchError = null;

  // form fields
  let selectedModels = new Set();
  let preset = 'standard';
  let taskType = 's_rt';
  let haystackSource = 'paul_graham';
  let advancedOpen = false;
  let customContextLengths = '';   // comma-separated ints
  let customDepthPercents = '';    // comma-separated floats

  // cost estimate
  let estimating = false;
  let costEstimate = null;
  let estimateError = null;

  // submission
  let submitting = false;
  let submitError = null;

  // read ?task= query param to pre-select task
  onMount(async () => {
    const taskParam = $page.url.searchParams.get('task');
    if (taskParam) {
      const normalised = taskParam.replace('-', '_');
      if (TASK_TYPES.find(t => t.id === normalised)) taskType = normalised;
    }

    try {
      const res = await fetch('/api/providers');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      allProviders = await res.json();
    } catch (e) {
      fetchError = e.message;
    } finally {
      loadingProviders = false;
    }
  });

  // Flatten all models from configured providers into selectable list
  $: availableModels = Object.entries(allProviders)
    .filter(([, info]) => info.configured)
    .flatMap(([provider, info]) =>
      (info.models ?? []).map(m => ({ id: `${provider}/${m}`, label: m, provider }))
    );

  function toggleModel(id) {
    if (selectedModels.has(id)) {
      selectedModels.delete(id);
    } else {
      selectedModels.add(id);
    }
    selectedModels = new Set(selectedModels);
  }

  // Fetch cost estimate whenever key inputs change
  $: if (!loadingProviders && selectedModels.size > 0) {
    fetchCostEstimate();
  }

  async function fetchCostEstimate() {
    estimating = true;
    estimateError = null;
    costEstimate = null;
    try {
      const payload = buildPayload(true);
      const res = await fetch('/api/experiments', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        const data = await res.json();
        costEstimate = data.cost_estimate ?? data;
      } else {
        // Fall back to dedicated endpoint
        const qres = await fetch(
          `/api/experiments/cost-estimate?preset=${preset}&task_type=${taskType}&models=${[...selectedModels].join(',')}`
        );
        if (qres.ok) costEstimate = await qres.json();
        else estimateError = `HTTP ${res.status}`;
      }
    } catch (e) {
      estimateError = e.message;
    } finally {
      estimating = false;
    }
  }

  function buildPayload(dryRun = false) {
    const payload = {
      models: [...selectedModels],
      preset,
      task_type: taskType,
      haystack_source: haystackSource,
      dry_run: dryRun,
    };
    if (customContextLengths.trim()) {
      payload.context_lengths = customContextLengths
        .split(',')
        .map(s => parseInt(s.trim(), 10))
        .filter(n => !isNaN(n));
    }
    if (customDepthPercents.trim()) {
      payload.depth_percents = customDepthPercents
        .split(',')
        .map(s => parseFloat(s.trim()))
        .filter(n => !isNaN(n));
    }
    return payload;
  }

  async function runExperiment() {
    if (selectedModels.size === 0) return;
    submitting = true;
    submitError = null;
    try {
      const res = await fetch('/api/experiments', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildPayload(false)),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail ?? `HTTP ${res.status}`);
      }
      const exp = await res.json();
      goto(`/experiments/${exp.id}/progress`);
    } catch (e) {
      submitError = e.message;
      submitting = false;
    }
  }
</script>

<svelte:head><title>New Experiment — HaystackBench</title></svelte:head>

<div class="max-w-3xl">
  <div class="mb-8">
    <h1 class="text-3xl font-bold">New Experiment</h1>
    <p class="text-gray-400 mt-1">Configure and launch a NIAH evaluation run.</p>
  </div>

  <!-- ── 1. Model selection ── -->
  <div class="card mb-5">
    <h2 class="text-base font-semibold mb-4">1. Select Models</h2>

    {#if loadingProviders}
      <p class="text-gray-400 text-sm">Loading providers…</p>
    {:else if fetchError}
      <p class="text-danger text-sm">Failed to load providers: {fetchError}</p>
    {:else if availableModels.length === 0}
      <p class="text-gray-400 text-sm">
        No models available. <a href="/models" class="text-accent">Configure a provider first →</a>
      </p>
    {:else}
      <div class="grid grid-cols-2 gap-2">
        {#each availableModels as model}
          <label
            class="flex items-center gap-3 px-3 py-2 rounded-lg border cursor-pointer transition-colors
                   {selectedModels.has(model.id)
                     ? 'border-accent bg-accent/10 text-white'
                     : 'border-gray-700 bg-navy-900 text-gray-300 hover:border-gray-500'}"
          >
            <input
              type="checkbox"
              class="accent-accent"
              checked={selectedModels.has(model.id)}
              on:change={() => toggleModel(model.id)}
            />
            <div class="min-w-0">
              <p class="text-sm font-medium truncate">{model.label}</p>
              <p class="text-xs text-gray-500 capitalize">{model.provider}</p>
            </div>
          </label>
        {/each}
      </div>
    {/if}
  </div>

  <!-- ── 2. Preset ── -->
  <div class="card mb-5">
    <h2 class="text-base font-semibold mb-4">2. Sweep Preset</h2>
    <div class="grid grid-cols-3 gap-3">
      {#each PRESETS as p}
        <button
          type="button"
          on:click={() => preset = p.id}
          class="text-left rounded-lg border p-3 transition-colors
                 {preset === p.id
                   ? 'border-accent bg-accent/10'
                   : 'border-gray-700 bg-navy-900 hover:border-gray-500'}"
        >
          <p class="font-semibold text-sm mb-1">{p.label}</p>
          <p class="text-xs text-gray-400">{p.desc}</p>
        </button>
      {/each}
    </div>
  </div>

  <!-- ── 3. Task type & haystack source ── -->
  <div class="card mb-5">
    <h2 class="text-base font-semibold mb-4">3. Task &amp; Haystack</h2>
    <div class="grid grid-cols-2 gap-4">
      <div>
        <label class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">Task Type</label>
        <select
          bind:value={taskType}
          class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-accent"
        >
          {#each TASK_TYPES as t}
            <option value={t.id}>{t.label}</option>
          {/each}
        </select>
      </div>
      <div>
        <label class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">Haystack Source</label>
        <select
          bind:value={haystackSource}
          class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-accent"
        >
          {#each HAYSTACK_SOURCES as s}
            <option value={s.id}>{s.label}</option>
          {/each}
        </select>
      </div>
    </div>
  </div>

  <!-- ── 4. Advanced options (collapsible) ── -->
  <div class="card mb-5">
    <button
      type="button"
      class="flex items-center gap-2 text-sm font-semibold w-full text-left"
      on:click={() => advancedOpen = !advancedOpen}
    >
      <span class="transition-transform {advancedOpen ? 'rotate-90' : ''}">▶</span>
      Advanced Options
    </button>

    {#if advancedOpen}
      <div class="mt-4 grid grid-cols-2 gap-4">
        <div>
          <label class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">
            Custom Context Lengths
          </label>
          <input
            type="text"
            placeholder="e.g. 1000, 4000, 16000"
            bind:value={customContextLengths}
            class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent font-mono"
          />
          <p class="text-xs text-gray-500 mt-1">Comma-separated token counts. Leave empty to use preset defaults.</p>
        </div>
        <div>
          <label class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">
            Custom Depth Percents
          </label>
          <input
            type="text"
            placeholder="e.g. 0, 25, 50, 75, 100"
            bind:value={customDepthPercents}
            class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent font-mono"
          />
          <p class="text-xs text-gray-500 mt-1">Comma-separated percentages (0–100). Leave empty to use preset defaults.</p>
        </div>
      </div>
    {/if}
  </div>

  <!-- ── 5. Cost estimate ── -->
  <div class="card mb-5">
    <h2 class="text-base font-semibold mb-3">Cost Estimate</h2>
    {#if selectedModels.size === 0}
      <p class="text-gray-500 text-sm">Select at least one model to see an estimate.</p>
    {:else if estimating}
      <p class="text-gray-400 text-sm">Calculating…</p>
    {:else if estimateError}
      <p class="text-warning text-sm">Could not fetch estimate: {estimateError}</p>
    {:else if costEstimate}
      <div class="grid grid-cols-3 gap-4 text-center">
        <div class="bg-navy-900 rounded-lg p-3">
          <p class="text-xs text-gray-500 mb-1">Total Cells</p>
          <p class="text-lg font-bold">{costEstimate.total_cells ?? '—'}</p>
        </div>
        <div class="bg-navy-900 rounded-lg p-3">
          <p class="text-xs text-gray-500 mb-1">Est. Tokens</p>
          <p class="text-lg font-bold">{(costEstimate.estimated_tokens ?? 0).toLocaleString()}</p>
        </div>
        <div class="bg-navy-900 rounded-lg p-3">
          <p class="text-xs text-gray-500 mb-1">Est. Cost (USD)</p>
          <p class="text-lg font-bold text-warning">
            ${typeof costEstimate.estimated_cost_usd === 'number'
              ? costEstimate.estimated_cost_usd.toFixed(4)
              : '—'}
          </p>
        </div>
      </div>
    {:else}
      <p class="text-gray-500 text-sm">No estimate available.</p>
    {/if}
  </div>

  <!-- ── Submit ── -->
  {#if submitError}
    <p class="text-danger text-sm mb-3">Error: {submitError}</p>
  {/if}

  <div class="flex items-center gap-3">
    <button
      class="btn-primary px-6 py-3 text-base"
      disabled={submitting || selectedModels.size === 0}
      on:click={runExperiment}
    >
      {submitting ? 'Launching…' : 'Run Experiment'}
    </button>
    <a href="/" class="btn-ghost px-4 py-2 text-sm">Cancel</a>
  </div>
</div>
