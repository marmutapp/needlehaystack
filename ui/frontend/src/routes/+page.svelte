<script>
  import { onMount } from 'svelte';

  let experiments = [];
  let loading = true;
  let error = null;

  onMount(async () => {
    try {
      const res = await fetch('/api/experiments');
      if (res.ok) {
        experiments = await res.json();
      }
    } catch (e) {
      error = e.message;
    } finally {
      loading = false;
    }
  });

  const statusColor = (status) => ({
    complete: 'badge-success',
    running: 'badge-warning',
    failed: 'badge-danger',
    pending: 'badge-info',
  }[status] || 'badge-info');
</script>

<svelte:head><title>Dashboard — HaystackBench</title></svelte:head>

<div class="max-w-5xl">
  <div class="flex items-center justify-between mb-8">
    <div>
      <h1 class="text-3xl font-bold">Dashboard</h1>
      <p class="text-gray-400 mt-1">NIAH evaluation experiments and results</p>
    </div>
    <a href="/experiments/new" class="btn-primary">+ New Experiment</a>
  </div>

  <!-- Quick start cards -->
  <div class="grid grid-cols-4 gap-4 mb-8">
    {#each [
      { type: 's-rt', label: 'Single-Needle Retrieval', desc: 'Classic NIAH test' },
      { type: 'm-rt', label: 'Multi-Needle Retrieval', desc: 'Retrieve N facts' },
      { type: 'm-rs', label: 'Multi-Needle Reasoning', desc: 'Synthesize facts' },
      { type: 'atc', label: 'Ancestral Trace', desc: 'Multi-hop reasoning' },
    ] as task}
      <a href="/experiments/new?task={task.type}" class="card hover:border-accent border border-transparent transition-colors cursor-pointer block">
        <h3 class="font-semibold text-sm">{task.label}</h3>
        <p class="text-xs text-gray-400 mt-1">{task.desc}</p>
      </a>
    {/each}
  </div>

  <!-- Recent experiments -->
  <div class="card">
    <h2 class="text-lg font-semibold mb-4">Recent Experiments</h2>
    {#if loading}
      <div class="text-gray-400 text-sm">Loading...</div>
    {:else if error}
      <div class="text-danger text-sm">Error: {error}</div>
    {:else if experiments.length === 0}
      <div class="text-gray-400 text-sm py-8 text-center">
        No experiments yet. <a href="/experiments/new" class="text-accent">Start your first one →</a>
      </div>
    {:else}
      <table class="w-full text-sm">
        <thead>
          <tr class="text-left text-gray-400 border-b border-gray-700">
            <th class="pb-3">Name</th>
            <th class="pb-3">Status</th>
            <th class="pb-3 text-right">Progress</th>
            <th class="pb-3 text-right">Created</th>
          </tr>
        </thead>
        <tbody>
          {#each experiments.slice(0, 10) as exp}
            <tr class="border-b border-gray-800 hover:bg-navy-800/50">
              <td class="py-3">
                <a href="/experiments/{exp.id}/results" class="text-white hover:text-accent">
                  {exp.name}
                </a>
              </td>
              <td class="py-3">
                <span class="badge {statusColor(exp.status)}">{exp.status}</span>
              </td>
              <td class="py-3 text-right text-gray-400">
                {exp.completed_cells}/{exp.total_cells}
              </td>
              <td class="py-3 text-right text-gray-400">
                {exp.created_at?.slice(0, 10)}
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
    {/if}
  </div>
</div>
