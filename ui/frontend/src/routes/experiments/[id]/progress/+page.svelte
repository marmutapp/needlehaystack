<script>
  import { onMount, onDestroy } from 'svelte';
  import { page } from '$app/stores';

  const id = $page.params.id;

  let experiment = null;
  let cells = [];          // live cell results streamed over WebSocket
  let connected = false;
  let wsError = null;
  let complete = false;
  let ws = null;

  // Derived
  $: totalCells = experiment?.total_cells ?? 0;
  $: completedCells = cells.length;
  $: progressPct = totalCells > 0 ? Math.min(100, (completedCells / totalCells) * 100) : 0;
  $: accuracy = cells.length > 0
    ? (cells.filter(c => c.pass).length / cells.length) * 100
    : null;

  onMount(async () => {
    // 1. Fetch experiment metadata
    try {
      const res = await fetch(`/api/experiments/${id}`);
      if (res.ok) experiment = await res.json();
    } catch (_) {}

    // 2. Open WebSocket
    openWebSocket();
  });

  onDestroy(() => {
    if (ws) ws.close();
  });

  function openWebSocket() {
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const wsUrl = `${proto}://${window.location.host}/ws/experiments/${id}/progress`;
    ws = new WebSocket(wsUrl);

    ws.onopen = () => {
      connected = true;
      wsError = null;
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === 'cell_result') {
          cells = [...cells, msg.data];
        } else if (msg.type === 'experiment_complete') {
          complete = true;
          if (msg.data) {
            cells = msg.data.cells ?? cells;
            experiment = { ...experiment, ...msg.data.experiment };
          }
          ws.close();
        } else if (msg.type === 'experiment_metadata') {
          experiment = { ...experiment, ...msg.data };
        } else if (msg.type === 'error') {
          wsError = msg.data?.message ?? 'Unknown error from server.';
        }
      } catch (_) {}
    };

    ws.onerror = () => {
      wsError = 'WebSocket connection error.';
      connected = false;
    };

    ws.onclose = () => {
      connected = false;
    };
  }

  function fmt(val, decimals = 1) {
    if (val == null) return '—';
    return typeof val === 'number' ? val.toFixed(decimals) : val;
  }

  function latencyMs(cell) {
    if (cell.latency_ms != null) return `${Math.round(cell.latency_ms)} ms`;
    if (cell.latency != null)    return `${Math.round(cell.latency * 1000)} ms`;
    return '—';
  }
</script>

<svelte:head><title>Progress — HaystackBench</title></svelte:head>

<div class="max-w-5xl">
  <!-- Header -->
  <div class="flex items-start justify-between mb-8">
    <div>
      <h1 class="text-3xl font-bold">
        {experiment?.name ?? `Experiment ${id}`}
      </h1>
      <div class="flex items-center gap-4 mt-2 text-sm text-gray-400">
        {#if experiment?.task_type}
          <span>Task: <span class="text-white font-mono">{experiment.task_type}</span></span>
        {/if}
        {#if experiment?.models}
          <span>Models: <span class="text-white">{Array.isArray(experiment.models) ? experiment.models.join(', ') : experiment.models}</span></span>
        {/if}
      </div>
    </div>

    <!-- Connection indicator -->
    <div class="flex items-center gap-2 text-sm">
      <span
        class="w-2.5 h-2.5 rounded-full {connected ? 'bg-success' : complete ? 'bg-gray-500' : 'bg-warning'}"
      ></span>
      <span class="text-gray-400">
        {connected ? 'Live' : complete ? 'Finished' : 'Connecting…'}
      </span>
    </div>
  </div>

  {#if wsError}
    <div class="bg-danger/10 border border-danger/30 rounded-lg px-4 py-3 text-danger text-sm mb-6">
      {wsError}
    </div>
  {/if}

  <!-- Progress bar + stats -->
  <div class="card mb-6">
    <div class="flex items-end justify-between mb-3">
      <div>
        <p class="text-xs text-gray-500 uppercase tracking-wide font-semibold mb-1">Progress</p>
        <p class="text-2xl font-bold">
          {completedCells}
          <span class="text-gray-400 text-base font-normal">/ {totalCells || '?'} cells</span>
        </p>
      </div>
      <div class="text-right">
        <p class="text-xs text-gray-500 uppercase tracking-wide font-semibold mb-1">Accuracy</p>
        <p class="text-2xl font-bold {accuracy != null ? (accuracy >= 70 ? 'text-success' : accuracy >= 40 ? 'text-warning' : 'text-danger') : 'text-gray-400'}">
          {accuracy != null ? `${accuracy.toFixed(1)}%` : '—'}
        </p>
      </div>
    </div>

    <!-- Progress bar -->
    <div class="w-full bg-navy-900 rounded-full h-3 overflow-hidden">
      <div
        class="h-3 rounded-full transition-all duration-300 {complete ? 'bg-success' : 'bg-accent'}"
        style="width: {progressPct}%"
      ></div>
    </div>
    <p class="text-xs text-gray-500 mt-1 text-right">{progressPct.toFixed(0)}%</p>
  </div>

  <!-- Complete banner + View Results button -->
  {#if complete}
    <div class="bg-success/10 border border-success/30 rounded-lg px-4 py-4 flex items-center justify-between mb-6">
      <div>
        <p class="font-semibold text-success">Experiment complete!</p>
        <p class="text-sm text-gray-300 mt-0.5">All cells evaluated. View the full analysis below.</p>
      </div>
      <a href="/results/{id}" class="btn-primary">View Results →</a>
    </div>
  {/if}

  <!-- Live results table -->
  <div class="card">
    <h2 class="text-base font-semibold mb-4">
      Cell Results
      {#if cells.length > 0}
        <span class="text-gray-500 font-normal text-sm ml-2">({cells.length} received)</span>
      {/if}
    </h2>

    {#if cells.length === 0}
      <p class="text-gray-500 text-sm py-8 text-center">
        {connected ? 'Waiting for first result…' : 'No results yet.'}
      </p>
    {:else}
      <div class="overflow-x-auto">
        <table class="w-full text-sm">
          <thead>
            <tr class="text-left text-gray-400 border-b border-gray-700">
              <th class="pb-3 pr-4">Context (tokens)</th>
              <th class="pb-3 pr-4">Depth %</th>
              <th class="pb-3 pr-4">Score</th>
              <th class="pb-3 pr-4">Pass</th>
              <th class="pb-3">Latency</th>
            </tr>
          </thead>
          <tbody>
            {#each [...cells].reverse() as cell, i}
              <tr class="border-b border-gray-800 hover:bg-navy-800/40 {i === 0 && !complete ? 'bg-accent/5' : ''}">
                <td class="py-2 pr-4 font-mono text-xs">{cell.context_length?.toLocaleString() ?? '—'}</td>
                <td class="py-2 pr-4 font-mono text-xs">{cell.depth_percent != null ? `${cell.depth_percent}%` : '—'}</td>
                <td class="py-2 pr-4 font-mono text-xs">{fmt(cell.score)}</td>
                <td class="py-2 pr-4">
                  {#if cell.pass}
                    <span class="badge badge-success text-xs">PASS</span>
                  {:else}
                    <span class="badge badge-danger text-xs">FAIL</span>
                  {/if}
                </td>
                <td class="py-2 text-xs text-gray-400">{latencyMs(cell)}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    {/if}
  </div>
</div>
