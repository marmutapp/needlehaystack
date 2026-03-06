<script>
  import { onMount } from 'svelte';
  import { goto } from '$app/navigation';
  import { page } from '$app/stores';

  // ── static options ──────────────────────────────────────────────────────────
  const PRESETS = [
    {
      id: 'quick',
      label: 'Quick',
      desc: '3 context lengths × 5 depths. Fast sanity-check.',
      contextLengths: [4096, 16384, 65536],
      depths: 5,
      trials: 1,
    },
    {
      id: 'standard',
      label: 'Standard',
      desc: '6 context lengths × 11 depths. Good default.',
      contextLengths: [4096, 8192, 16384, 32768, 65536, 131072],
      depths: 11,
      trials: 1,
    },
    {
      id: 'large_context',
      label: 'Large Context',
      desc: '4 context lengths × 11 depths. Frontier models.',
      contextLengths: [131072, 262144, 524288, 950000],
      depths: 11,
      trials: 1,
    },
    {
      id: 'full',
      label: 'Full',
      desc: '9 context lengths × 21 depths × 3 trials. Publication-quality.',
      contextLengths: [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 950000],
      depths: 21,
      trials: 3,
    },
  ];

  // Compute estimated cell count based on current preset + task settings
  function estimatedCellsPerModel(presetId) {
    const p = PRESETS.find(x => x.id === presetId);
    if (!p) return '?';
    const ctxCount = p.contextLengths.length;
    const depthCount = p.depths;
    const trials = p.trials;

    // Parse custom num_needles or default
    let needleCounts = [1];
    if (isMultiNeedle) {
      if (customNumNeedles.trim()) {
        needleCounts = customNumNeedles.split(',').map(s => parseInt(s.trim(), 10)).filter(n => !isNaN(n) && n >= 1);
      } else {
        needleCounts = [3]; // default for multi-needle
      }
    }

    const depthIndependent = depthDistribution === 'uniform' || depthDistribution === 'bookends';
    let cells = 0;
    for (const n of needleCounts) {
      const d = (n > 1 && depthIndependent) ? 1 : depthCount;
      cells += ctxCount * d * trials;
    }
    return cells;
  }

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
  let customNumNeedles = '';       // comma-separated ints (m_rt / m_rs only)
  let depthDistribution = 'uniform';

  const MULTI_NEEDLE_TASKS = new Set(['m_rt', 'm_rs', 'counting', 'conflicting']);
  $: isMultiNeedle = MULTI_NEEDLE_TASKS.has(taskType);

  const DEPTH_DISTRIBUTIONS = [
    {
      id: 'uniform',
      label: 'Spread (uniform)',
      desc: 'Needles placed evenly across the whole document. Depth sweep values are ignored.',
    },
    {
      id: 'centered',
      label: 'Centered around depth',
      desc: 'Needles placed evenly around each depth sweep value. Depth axis remains meaningful.',
    },
    {
      id: 'bookends',
      label: 'Bookends',
      desc: 'First needle near document start, last near end, rest uniform. Depth ignored.',
    },
    {
      id: 'random',
      label: 'Random',
      desc: 'Needles placed at random positions. Depth sweep values are ignored.',
    },
  ];

  // custom needles
  let customNeedles = [];
  let selectedNeedleIds = new Set();
  let loadingNeedles = true;

  function toggleNeedle(id) {
    if (selectedNeedleIds.has(id)) {
      selectedNeedleIds.delete(id);
    } else {
      selectedNeedleIds.add(id);
    }
    selectedNeedleIds = new Set(selectedNeedleIds);
  }

  // cost estimate
  let estimating = false;
  let costEstimate = null;
  let estimateError = null;
  let _estimateTimer;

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

    const [providersRes, needlesRes] = await Promise.allSettled([
      fetch('/api/providers'),
      fetch('/api/settings/needles'),
    ]);

    // Providers
    try {
      if (providersRes.status === 'fulfilled' && providersRes.value.ok) {
        const data = await providersRes.value.json();
        const map = {};
        for (const p of data) {
          map[p.provider] = {
            configured: p.connected,
            models: p.models ?? [],
          };
        }
        allProviders = map;
      } else {
        fetchError = 'Failed to load providers';
      }
    } catch (e) {
      fetchError = e.message;
    } finally {
      loadingProviders = false;
    }

    // Custom needles
    try {
      if (needlesRes.status === 'fulfilled' && needlesRes.value.ok) {
        customNeedles = await needlesRes.value.json();
      }
    } catch (_) {
      // silently ignore — custom needles are optional
    } finally {
      loadingNeedles = false;
    }
  });

  // Flatten all models from configured providers into selectable list
  $: availableModels = Object.entries(allProviders)
    .filter(([, info]) => info.configured)
    .flatMap(([provider, info]) =>
      (info.models ?? []).map(m => ({
        id: `${provider}/${m.model_id}`,
        label: m.display_name || m.model_id,
        provider,
      }))
    );

  function toggleModel(id) {
    if (selectedModels.has(id)) {
      selectedModels.delete(id);
    } else {
      selectedModels.add(id);
    }
    selectedModels = new Set(selectedModels);
  }

  // Fetch cost estimate whenever any input that affects cost changes.
  // Svelte only tracks variables referenced directly in a $: block, not
  // inside called functions — so we list every dep that buildPayload() reads.
  $: {
    preset; taskType; haystackSource;
    customContextLengths; customDepthPercents; customNumNeedles;
    depthDistribution; selectedNeedleIds; selectedModels;
    if (!loadingProviders && selectedModels.size > 0) {
      clearTimeout(_estimateTimer);
      _estimateTimer = setTimeout(fetchCostEstimate, 350);
    }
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
    if (isMultiNeedle && customNumNeedles.trim()) {
      payload.num_needles = customNumNeedles
        .split(',')
        .map(s => parseInt(s.trim(), 10))
        .filter(n => !isNaN(n) && n >= 1);
    }
    if (isMultiNeedle) {
      payload.depth_distribution = depthDistribution;
    }
    if (selectedNeedleIds.size > 0) {
      payload.custom_needle_ids = [...selectedNeedleIds];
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
    <div class="grid grid-cols-2 sm:grid-cols-4 gap-3">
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
          {#if preset === p.id}
            <p class="text-xs text-accent mt-1 font-mono">~{estimatedCellsPerModel(p.id)} cells/model</p>
          {/if}
        </button>
      {/each}
    </div>
  </div>

  <!-- ── 3. Task type & haystack source ── -->
  <div class="card mb-5">
    <h2 class="text-base font-semibold mb-4">3. Task &amp; Haystack</h2>
    <div class="grid grid-cols-2 gap-4">
      <div>
        <label for="task-type" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">Task Type</label>
        <select
          id="task-type"
          bind:value={taskType}
          class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-accent"
        >
          {#each TASK_TYPES as t}
            <option value={t.id}>{t.label}</option>
          {/each}
        </select>
      </div>
      <div>
        <label for="haystack-source" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">Haystack Source</label>
        <select
          id="haystack-source"
          bind:value={haystackSource}
          class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-accent"
        >
          {#each HAYSTACK_SOURCES as s}
            <option value={s.id}>{s.label}</option>
          {/each}
        </select>
      </div>
    </div>

    {#if isMultiNeedle}
      <div class="mt-4 pt-4 border-t border-gray-700 space-y-4">
        <!-- Needle count -->
        <div>
          <label for="num-needles" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">
            Number of Needles
          </label>
          <input
            id="num-needles"
            type="text"
            placeholder="e.g. 2, 3, 5  (default: 3)"
            bind:value={customNumNeedles}
            class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent font-mono"
          />
          <p class="text-xs text-gray-500 mt-1">
            Comma-separated counts to sweep. Leave empty to use the default (3 needles).
            Each value adds a dimension to the evaluation grid.
          </p>
        </div>

        <!-- Depth distribution -->
        <div>
          <p class="block text-xs text-gray-400 mb-2 uppercase tracking-wide font-semibold">
            Needle Placement
          </p>
          <div class="grid grid-cols-2 gap-2">
            {#each DEPTH_DISTRIBUTIONS as d}
              <button
                type="button"
                on:click={() => depthDistribution = d.id}
                class="text-left rounded-lg border p-2.5 transition-colors
                       {depthDistribution === d.id
                         ? 'border-accent bg-accent/10'
                         : 'border-gray-700 bg-navy-900 hover:border-gray-500'}"
              >
                <p class="font-semibold text-xs mb-0.5">{d.label}</p>
                <p class="text-xs text-gray-400 leading-snug">{d.desc}</p>
              </button>
            {/each}
          </div>
        </div>
      </div>
    {/if}
  </div>

  <!-- ── 4. Custom Needles (optional) ── -->
  <div class="card mb-5">
    <h2 class="text-base font-semibold mb-1">4. Custom Needles <span class="text-gray-500 font-normal text-sm">(optional)</span></h2>
    <p class="text-xs text-gray-400 mb-4">
      Select needles from your library to use instead of auto-generated ones.
      Leave all unchecked to use the default generated needles.
    </p>

    {#if loadingNeedles}
      <p class="text-gray-400 text-sm">Loading needle library…</p>
    {:else if customNeedles.length === 0}
      <p class="text-gray-500 text-sm">
        No custom needles configured.
        <a href="/settings" class="text-accent hover:underline">Add needles in Settings →</a>
      </p>
    {:else}
      <div class="space-y-2">
        {#each customNeedles as needle}
          <label
            class="flex items-start gap-3 px-3 py-2.5 rounded-lg border cursor-pointer transition-colors
                   {selectedNeedleIds.has(needle.id)
                     ? 'border-accent bg-accent/10 text-white'
                     : 'border-gray-700 bg-navy-900 text-gray-300 hover:border-gray-500'}"
          >
            <input
              type="checkbox"
              class="accent-accent mt-0.5 shrink-0"
              checked={selectedNeedleIds.has(needle.id)}
              on:change={() => toggleNeedle(needle.id)}
            />
            <div class="min-w-0 flex-1">
              <p class="text-sm font-medium">
                {#if needle.name}
                  <span>{needle.name}</span><span class="text-gray-500 font-normal"> — </span>
                {:else}
                  <span class="italic text-gray-400">Unnamed</span><span class="text-gray-500 font-normal"> — </span>
                {/if}
                <span class="font-mono text-xs text-gray-400">{needle.needle_text.slice(0, 80)}{needle.needle_text.length > 80 ? '…' : ''}</span>
              </p>
              <p class="text-xs text-gray-500 mt-0.5">
                Expected: <span class="font-mono text-gray-300">{needle.expected_answer}</span>
                {#if needle.question}
                  · Q: <span class="text-gray-300">{needle.question}</span>
                {/if}
              </p>
            </div>
          </label>
        {/each}
      </div>

      {#if selectedNeedleIds.size > 0}
        <p class="text-xs text-accent mt-2">
          {selectedNeedleIds.size} needle{selectedNeedleIds.size > 1 ? 's' : ''} selected — will be used cyclically across all cells.
        </p>
      {/if}
    {/if}
  </div>

  <!-- ── 5. Advanced options (collapsible) ── -->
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
          <label for="custom-ctx" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">
            Custom Context Lengths
          </label>
          <input
            id="custom-ctx"
            type="text"
            placeholder="e.g. 4096, 32768, 131072, 1000000"
            bind:value={customContextLengths}
            class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent font-mono"
          />
          <p class="text-xs text-gray-500 mt-1">Comma-separated token counts (up to 1M). Leave empty to use preset defaults.</p>
        </div>
        <div>
          <label for="custom-depth" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">
            Custom Depth Percents
          </label>
          <input
            id="custom-depth"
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
      <div class="grid grid-cols-3 gap-4 text-center mb-4">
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

      {#if costEstimate.skipped_by_model && Object.keys(costEstimate.skipped_by_model).length > 0}
        <div class="rounded-lg border border-yellow-600/40 bg-yellow-900/20 px-4 py-3 text-sm">
          <p class="font-semibold text-yellow-400 mb-2">⚠ Context length mismatch</p>
          <p class="text-gray-300 mb-2 text-xs">
            The following context lengths exceed each model's maximum and will be skipped automatically:
          </p>
          <ul class="space-y-1">
            {#each Object.entries(costEstimate.skipped_by_model) as [model, lengths]}
              <li class="text-xs text-gray-300">
                <span class="font-mono text-white">{model}</span>
                — skipping
                <span class="font-mono text-yellow-300">
                  {lengths.map(n => n >= 1_000_000 ? (n/1_000_000).toFixed(1)+'M' : n >= 1000 ? Math.round(n/1000)+'K' : n).join(', ')}
                </span>
              </li>
            {/each}
          </ul>
        </div>
      {/if}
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
